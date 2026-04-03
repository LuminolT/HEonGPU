// FHE BSGS GEMM Benchmark for HEonGPU
// Experiment 040: Baby-step Giant-step optimized CKKS matrix-vector multiply
//
// Implements the Halevi-Shoup diagonal method with BSGS optimization:
//
// Standard diagonal method:
//   y = sum_{k=0}^{d_in-1} rot(ct, k) * diag_k(W)
//   Cost: d_in rotations + d_in multiply_plain
//
// BSGS optimization:
//   baby_step = ceil(sqrt(d_in)), giant_step = ceil(d_in / baby_step)
//   Baby-step: precompute rot(ct, j) for j = 0..baby_step-1
//   Giant-step: for i = 0..giant_step-1:
//     inner_sum = sum_{j=0}^{baby_step-1} rot(ct, j) * diag_{i*baby_step + j}(W)
//     y += rot(inner_sum, i * baby_step)
//   Cost: baby_step + giant_step rotations = O(2*sqrt(d_in))
//
// Diagonal encoding for [d_in x d_out] cipher-plaintext matmul:
//   For output slot k: y[k] = sum_{j=0}^{d_in-1} x[j] * W[j][k]
//   Using diagonal packing (wrap-around indexing in slot space):
//     diag_k[s] = W[(s+k) mod d_in][(s) mod d_out] for matmul
//
// For single-token (batch=1) with d_in input slots:
//   We pack x[0..d_in-1] into a single ciphertext.
//   Each diagonal is a plaintext vector in the slot space.
//   The result ciphertext has the output in the first d_out slots
//   (or we need multiple output ciphertexts if d_out > slots).
//
// NOTE: For d_out > d_in, we split into ceil(d_out/d_in) independent matmuls,
// each producing d_in output values packed in one ciphertext.

#include <heongpu/heongpu.hpp>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
#include <numeric>

constexpr auto Scheme = heongpu::Scheme::CKKS;

static double now_ms() {
    auto t = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
}

// Plaintext reference matmul
std::vector<double> ref_matvec(const std::vector<double>& x,
                                const std::vector<std::vector<double>>& W,
                                int d_in, int d_out) {
    std::vector<double> y(d_out, 0.0);
    for (int j = 0; j < d_out; j++)
        for (int i = 0; i < d_in; i++)
            y[j] += x[i] * W[i][j];
    return y;
}

// Extract BSGS-adjusted diagonal for the Halevi-Shoup method.
//
// In the standard diagonal method:
//   result[s] = sum_{k=0}^{d_in-1} rot(x, k)[s] * diag_k[s]
//   diag_k[s] = W[(s+k) % d_in][col_start + s]
//
// In BSGS with k = i*baby_step + j:
//   baby_j = rot(x, j) for j=0..bs-1
//   inner_i = sum_j baby_j * bsgs_diag[i][j]
//   result = sum_i rot(inner_i, i*bs)
//
// For correctness, bsgs_diag must be pre-shifted:
//   bsgs_diag[i][j][s'] = standard_diag_{i*bs+j}[(s' - i*bs) mod slots]
// where standard_diag_k[s] = W[(s+k) % d_in][col_start + (s % d_in)]
//
// This ensures that after the giant-step rotation, the values end up
// in the correct output slots.
std::vector<double> extract_bsgs_diagonal(const std::vector<std::vector<double>>& W,
                                           int d_in, int col_start, int num_cols,
                                           int diag_k, int giant_shift,
                                           int slots) {
    std::vector<double> diag(slots, 0.0);
    for (int sp = 0; sp < slots; sp++) {
        // s = (sp - giant_shift) mod slots  (the target output slot)
        int s = ((sp - giant_shift) % slots + slots) % slots;
        // Only fill in valid output positions
        if (s < num_cols) {
            int row = (s + diag_k) % d_in;
            diag[sp] = W[row][col_start + s];
        }
    }
    return diag;
}

struct BenchResult {
    int d_in, d_out;
    int baby_step, giant_step;
    int num_output_cts;  // ceil(d_out / d_in) output ciphertexts
    double setup_ms;
    double keygen_ms;
    double encode_encrypt_ms;
    double diag_encode_ms;
    double gemm_baby_rot_ms;
    double gemm_mulplain_ms;
    double gemm_add_ms;
    double gemm_giant_rot_ms;
    double gemm_rescale_ms;
    double gemm_total_ms;
    double decrypt_decode_ms;
    double total_e2e_ms;
    double max_abs_err;
    double mean_abs_err;
    int total_rotations;
    int total_mulplains;
};

BenchResult run_bsgs_benchmark(int d_in, int d_out) {
    BenchResult res = {};
    res.d_in = d_in;
    res.d_out = d_out;

    int poly_degree = 8192;
    int slots = poly_degree / 2;
    double scale_bits = 30.0;
    // Need 2 multiplicative levels: one for multiply_plain, one for the multiply during BSGS accumulation
    // Actually for cipher-plain multiply + rescale, we consume 1 level per multiply_plain.
    // BSGS: we do multiply_plain (costs 1 level), then add (free), then rotate (free).
    // So we need only 1 multiply_plain level for the diagonal method.
    std::vector<int> Q_bits = {60, 30, 30, 30};
    std::vector<int> P_bits = {60};

    // BSGS parameters
    // For d_in values, baby_step = ceil(sqrt(d_in))
    res.baby_step = (int)std::ceil(std::sqrt((double)d_in));
    res.giant_step = (d_in + res.baby_step - 1) / res.baby_step;
    // Number of output ciphertexts: each holds d_in output values
    // So we need ceil(d_out / d_in) output ciphertexts
    res.num_output_cts = (d_out + d_in - 1) / d_in;

    std::cout << "\n========================================================" << std::endl;
    std::cout << "BSGS GEMM: [1," << d_in << "] x [" << d_in << "," << d_out << "]" << std::endl;
    std::cout << "  baby_step=" << res.baby_step << " giant_step=" << res.giant_step
              << " output_cts=" << res.num_output_cts << std::endl;
    std::cout << "  Rotations: " << res.baby_step << " (baby) + "
              << res.giant_step * res.num_output_cts << " (giant) = "
              << res.baby_step + res.giant_step * res.num_output_cts << " total" << std::endl;
    std::cout << "  vs naive: " << d_out << " rotation-sums of log2(" << d_in << ")="
              << (int)std::ceil(std::log2(d_in)) << " steps = "
              << d_out * (int)std::ceil(std::log2(d_in)) << " rotations" << std::endl;
    std::cout << "========================================================" << std::endl;

    // =====================================================
    // 1. Setup: context, keys
    // =====================================================
    double t0 = now_ms();
    heongpu::HEContext<Scheme> ctx = heongpu::GenHEContext<Scheme>();
    ctx->set_poly_modulus_degree(poly_degree);
    ctx->set_coeff_modulus_bit_sizes(Q_bits, P_bits);
    ctx->generate();
    double scale = std::pow(2.0, scale_bits);

    heongpu::HEKeyGenerator<Scheme> keygen(ctx);
    heongpu::Secretkey<Scheme> sk(ctx);
    keygen.generate_secret_key(sk);
    heongpu::Publickey<Scheme> pk(ctx);
    keygen.generate_public_key(pk, sk);
    heongpu::Relinkey<Scheme> rlk(ctx);
    keygen.generate_relin_key(rlk, sk);
    double t1 = now_ms();
    res.setup_ms = t1 - t0;

    // Generate Galois keys for BSGS shifts
    // Baby-step shifts: 0, 1, 2, ..., baby_step-1
    // Giant-step shifts: 0, baby_step, 2*baby_step, ..., (giant_step-1)*baby_step
    // We need both positive shifts. Shift 0 is free (no rotation needed).
    t0 = now_ms();
    std::vector<int> bsgs_shifts;
    // Baby-step shifts (1 to baby_step-1, skip 0)
    for (int j = 1; j < res.baby_step; j++) {
        bsgs_shifts.push_back(j);
    }
    // Giant-step shifts (baby_step, 2*baby_step, etc.)
    for (int i = 1; i < res.giant_step; i++) {
        int shift = i * res.baby_step;
        if (shift < slots) {  // Can't rotate more than slots
            bsgs_shifts.push_back(shift);
        }
    }
    // Remove duplicates and sort
    std::sort(bsgs_shifts.begin(), bsgs_shifts.end());
    bsgs_shifts.erase(std::unique(bsgs_shifts.begin(), bsgs_shifts.end()), bsgs_shifts.end());

    std::cout << "  Galois key shifts (" << bsgs_shifts.size() << " keys): ";
    for (int i = 0; i < std::min((int)bsgs_shifts.size(), 10); i++)
        std::cout << bsgs_shifts[i] << " ";
    if ((int)bsgs_shifts.size() > 10) std::cout << "...";
    std::cout << std::endl;

    heongpu::Galoiskey<Scheme> glk(ctx, bsgs_shifts);
    keygen.generate_galois_key(glk, sk);
    t1 = now_ms();
    res.keygen_ms = t1 - t0;
    std::cout << "  Galois keygen: " << std::fixed << std::setprecision(1) << res.keygen_ms << " ms" << std::endl;

    heongpu::HEEncoder<Scheme> encoder(ctx);
    heongpu::HEEncryptor<Scheme> encryptor(ctx, pk);
    heongpu::HEDecryptor<Scheme> decryptor(ctx, sk);
    heongpu::HEArithmeticOperator<Scheme> ops(ctx, encoder);

    // =====================================================
    // 2. Generate random data
    // =====================================================
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    std::vector<double> x(d_in);
    for (auto& v : x) v = dist(rng);
    std::vector<std::vector<double>> W(d_in, std::vector<double>(d_out));
    for (auto& row : W)
        for (auto& v : row) v = dist(rng);
    auto ref_y = ref_matvec(x, W, d_in, d_out);

    // =====================================================
    // 3. Encode and encrypt input
    // =====================================================
    // IMPORTANT: For d_in < slots, we replicate x to fill all slots.
    // This ensures that rotation (which wraps cyclically in slot space)
    // gives correct results for the diagonal method.
    // x_padded[i] = x[i % d_in] for all i in [0, slots)
    t0 = now_ms();
    std::vector<double> x_padded(slots, 0.0);
    for (int i = 0; i < slots; i++) x_padded[i] = x[i % d_in];
    heongpu::Plaintext<Scheme> x_pt(ctx);
    encoder.encode(x_pt, x_padded, scale);
    heongpu::Ciphertext<Scheme> x_ct(ctx);
    encryptor.encrypt(x_ct, x_pt);
    t1 = now_ms();
    res.encode_encrypt_ms = t1 - t0;

    // =====================================================
    // 4. Pre-encode BSGS-adjusted diagonal plaintexts (offline, not counted in latency)
    // =====================================================
    // For each output chunk c and each diagonal k = i*bs + j:
    //   Encode the BSGS-adjusted diagonal which accounts for the giant-step shift
    t0 = now_ms();
    // diag_pts[c][i][j] = encoded BSGS diagonal for output chunk c, giant step i, baby step j
    struct DiagStore {
        std::vector<std::vector<std::vector<heongpu::Plaintext<Scheme>>>> data;
    };
    DiagStore diag_store;
    int total_diags = 0;
    for (int c = 0; c < res.num_output_cts; c++) {
        int col_start = c * d_in;
        int num_cols = std::min(d_in, d_out - col_start);
        std::vector<std::vector<heongpu::Plaintext<Scheme>>> giant_diags;
        for (int i = 0; i < res.giant_step; i++) {
            int giant_shift = i * res.baby_step;
            std::vector<heongpu::Plaintext<Scheme>> baby_diags;
            for (int j = 0; j < res.baby_step; j++) {
                int k = i * res.baby_step + j;
                if (k >= d_in) {
                    // Pad with zero diagonal
                    std::vector<double> zero_vec(slots, 0.0);
                    heongpu::Plaintext<Scheme> pt(ctx);
                    encoder.encode(pt, zero_vec, scale);
                    baby_diags.push_back(std::move(pt));
                } else {
                    auto diag_vec = extract_bsgs_diagonal(W, d_in, col_start, num_cols,
                                                           k, giant_shift, slots);
                    heongpu::Plaintext<Scheme> pt(ctx);
                    encoder.encode(pt, diag_vec, scale);
                    baby_diags.push_back(std::move(pt));
                    total_diags++;
                }
            }
            giant_diags.push_back(std::move(baby_diags));
        }
        diag_store.data.push_back(std::move(giant_diags));
    }
    t1 = now_ms();
    res.diag_encode_ms = t1 - t0;
    std::cout << "  Diagonal encode (offline): " << std::fixed << std::setprecision(1)
              << res.diag_encode_ms << " ms (" << total_diags << " diagonals)" << std::endl;

    // =====================================================
    // 5. BSGS GEMM (online computation)
    // =====================================================
    // Synchronize GPU before timing
    cudaDeviceSynchronize();

    // Phase A: Baby-step rotations of the input
    // Pre-compute rot(ct, j) for j = 0, 1, ..., baby_step-1
    double t_baby_start = now_ms();
    std::vector<heongpu::Ciphertext<Scheme>> baby_cts;
    baby_cts.reserve(res.baby_step);
    // j=0: no rotation, just copy reference
    baby_cts.push_back(x_ct);  // copy constructor
    for (int j = 1; j < res.baby_step; j++) {
        baby_cts.emplace_back(ctx);
        ops.rotate_rows(x_ct, baby_cts.back(), glk, j);
    }
    cudaDeviceSynchronize();
    double t_baby_end = now_ms();
    res.gemm_baby_rot_ms = t_baby_end - t_baby_start;

    int baby_rots = res.baby_step - 1;  // j=0 is free
    std::cout << "  Baby-step rotations: " << res.gemm_baby_rot_ms << " ms ("
              << baby_rots << " rotations)" << std::endl;

    // Phase B + C: For each output chunk, compute the BSGS matmul
    double total_mulplain_ms = 0.0;
    double total_add_ms = 0.0;
    double total_giant_rot_ms = 0.0;
    double total_rescale_ms = 0.0;
    int total_rots = baby_rots;
    int total_muls = 0;

    std::vector<heongpu::Ciphertext<Scheme>> output_cts;

    for (int c = 0; c < res.num_output_cts; c++) {
        // Initialize accumulator for this output chunk
        // We'll build it up using BSGS
        bool first_giant = true;
        heongpu::Ciphertext<Scheme> acc(ctx);

        for (int i = 0; i < res.giant_step; i++) {
            // Inner (baby-step) accumulation:
            // inner_sum = sum_{j=0}^{baby_step-1} baby_cts[j] * bsgs_diag[c][i][j]
            bool first_baby = true;
            heongpu::Ciphertext<Scheme> inner_sum(ctx);

            for (int j = 0; j < res.baby_step; j++) {
                int k = i * res.baby_step + j;
                if (k >= d_in) break;  // Past the end

                // Multiply baby_cts[j] by BSGS-adjusted diagonal
                double tm0 = now_ms();
                heongpu::Ciphertext<Scheme> prod(ctx);
                ops.multiply_plain(baby_cts[j], diag_store.data[c][i][j], prod);
                cudaDeviceSynchronize();
                double tm1 = now_ms();
                total_mulplain_ms += (tm1 - tm0);
                total_muls++;

                // Accumulate
                double ta0 = now_ms();
                if (first_baby) {
                    inner_sum = std::move(prod);
                    first_baby = false;
                } else {
                    ops.add_inplace(inner_sum, prod);
                }
                cudaDeviceSynchronize();
                double ta1 = now_ms();
                total_add_ms += (ta1 - ta0);
            }

            // Rescale inner_sum before rotation (multiply_plain sets rescale_required)
            {
                double tr0 = now_ms();
                ops.rescale_inplace(inner_sum);
                cudaDeviceSynchronize();
                double tr1 = now_ms();
                total_rescale_ms += (tr1 - tr0);
            }

            // Giant-step rotation: rotate inner_sum by i * baby_step
            if (i > 0) {
                double tg0 = now_ms();
                heongpu::Ciphertext<Scheme> rotated(ctx);
                ops.rotate_rows(inner_sum, rotated, glk, i * res.baby_step);
                cudaDeviceSynchronize();
                double tg1 = now_ms();
                total_giant_rot_ms += (tg1 - tg0);
                total_rots++;
                inner_sum = std::move(rotated);
            }

            // Accumulate into output
            double ta0 = now_ms();
            if (first_giant) {
                acc = std::move(inner_sum);
                first_giant = false;
            } else {
                ops.add_inplace(acc, inner_sum);
            }
            cudaDeviceSynchronize();
            double ta1 = now_ms();
            total_add_ms += (ta1 - ta0);
        }

        output_cts.push_back(std::move(acc));
    }

    res.gemm_mulplain_ms = total_mulplain_ms;
    res.gemm_add_ms = total_add_ms;
    res.gemm_giant_rot_ms = total_giant_rot_ms;
    res.gemm_rescale_ms = total_rescale_ms;
    res.total_rotations = total_rots;
    res.total_mulplains = total_muls;
    res.gemm_total_ms = res.gemm_baby_rot_ms + res.gemm_mulplain_ms +
                        res.gemm_add_ms + res.gemm_giant_rot_ms + res.gemm_rescale_ms;

    std::cout << "  MulPlain:      " << std::fixed << std::setprecision(1)
              << res.gemm_mulplain_ms << " ms (" << total_muls << " ops)" << std::endl;
    std::cout << "  Add:           " << res.gemm_add_ms << " ms" << std::endl;
    std::cout << "  Giant-step rot:" << res.gemm_giant_rot_ms << " ms ("
              << (total_rots - baby_rots) << " rotations)" << std::endl;
    std::cout << "  Rescale:       " << res.gemm_rescale_ms << " ms ("
              << res.num_output_cts << " cts)" << std::endl;
    std::cout << "  GEMM total:    " << res.gemm_total_ms << " ms" << std::endl;
    std::cout << "  Total rotations: " << total_rots << std::endl;

    // =====================================================
    // 6. Decrypt and verify
    // =====================================================
    t0 = now_ms();
    std::vector<double> fhe_y(d_out, 0.0);
    for (int c = 0; c < res.num_output_cts; c++) {
        heongpu::Plaintext<Scheme> out_pt(ctx);
        decryptor.decrypt(out_pt, output_cts[c]);
        std::vector<double> decoded;
        encoder.decode(decoded, out_pt);

        int col_start = c * d_in;
        int num_cols = std::min(d_in, d_out - col_start);
        for (int s = 0; s < num_cols; s++) {
            fhe_y[col_start + s] = decoded[s];
        }
    }
    t1 = now_ms();
    res.decrypt_decode_ms = t1 - t0;

    res.total_e2e_ms = res.encode_encrypt_ms + res.gemm_total_ms + res.decrypt_decode_ms;

    // Error analysis
    res.max_abs_err = 0.0;
    res.mean_abs_err = 0.0;
    for (int j = 0; j < d_out; j++) {
        double e = std::abs(fhe_y[j] - ref_y[j]);
        res.max_abs_err = std::max(res.max_abs_err, e);
        res.mean_abs_err += e;
    }
    res.mean_abs_err /= d_out;

    std::cout << "  Decrypt+Decode:" << res.decrypt_decode_ms << " ms" << std::endl;
    std::cout << "  E2E total:     " << res.total_e2e_ms << " ms" << std::endl;
    std::cout << std::scientific;
    std::cout << "  Max abs error: " << res.max_abs_err << std::endl;
    std::cout << "  Mean abs error:" << res.mean_abs_err << std::endl;

    // Show a few values
    int show = std::min(5, d_out);
    for (int j = 0; j < show; j++) {
        std::cout << "    [" << j << "] ref=" << std::fixed << std::setprecision(6) << ref_y[j]
                  << "  fhe=" << fhe_y[j]
                  << "  err=" << std::scientific << std::abs(fhe_y[j] - ref_y[j]) << std::endl;
    }

    return res;
}

int main() {
    std::cout << "============================================================" << std::endl;
    std::cout << "FHE BSGS GEMM Benchmark (HEonGPU CKKS)" << std::endl;
    std::cout << "Experiment 040: Baby-step Giant-step Optimization" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "CKKS params: poly_degree=8192, slots=4096, scale=2^30" << std::endl;
    std::cout << "Q={60,30,30,30}, P={60}" << std::endl;
    std::cout << std::endl;

    // Warm up GPU
    std::cout << "Warming up GPU..." << std::endl;
    {
        heongpu::HEContext<Scheme> ctx = heongpu::GenHEContext<Scheme>();
        ctx->set_poly_modulus_degree(8192);
        ctx->set_coeff_modulus_bit_sizes({60, 30, 30, 30}, {60});
        ctx->generate();
    }

    // Test 1: Small verification (d_in=64, d_out=64)
    // baby_step=8, giant_step=8, 1 output ct
    // Rotations: 7 + 7 = 14 (vs naive: 64*6 = 384)
    std::cout << "\n*** Test 1: Small verification ***" << std::endl;
    auto r1 = run_bsgs_benchmark(64, 64);

    // Test 2: Medium (d_in=128, d_out=128)
    // baby_step=12, giant_step=11, 1 output ct
    // Rotations: 11 + 10 = 21 (vs naive: 128*7 = 896)
    std::cout << "\n*** Test 2: Medium verification ***" << std::endl;
    auto r2 = run_bsgs_benchmark(128, 128);

    // Test 3: O-projection (d_in=1024, d_out=1024)
    // baby_step=32, giant_step=32, 1 output ct
    // Rotations: 31 + 31 = 62 (vs naive: 1024*10 = 10240)
    std::cout << "\n*** Test 3: O-projection 1024x1024 ***" << std::endl;
    auto r3 = run_bsgs_benchmark(1024, 1024);

    // Test 4: QKV-projection (d_in=1024, d_out=3072)
    // baby_step=32, giant_step=32, 3 output cts
    // Rotations: 31 + 31*3 = 124 (vs naive: 3072*10 = 30720)
    std::cout << "\n*** Test 4: QKV-projection 1024x3072 ***" << std::endl;
    auto r4 = run_bsgs_benchmark(1024, 3072);

    // Summary table
    std::cout << "\n============================================================" << std::endl;
    std::cout << "SUMMARY" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::fixed << std::setprecision(1);

    auto print_row = [](const BenchResult& r) {
        std::cout << "| " << r.d_in << "x" << r.d_out
                  << " | bs=" << r.baby_step << " gs=" << r.giant_step
                  << " | " << r.total_rotations << " rots"
                  << " | " << r.gemm_baby_rot_ms << " ms baby"
                  << " | " << r.gemm_mulplain_ms << " ms mul"
                  << " | " << r.gemm_add_ms << " ms add"
                  << " | " << r.gemm_giant_rot_ms << " ms giant"
                  << " | " << r.gemm_rescale_ms << " ms rsc"
                  << " | " << r.gemm_total_ms << " ms total"
                  << " | " << std::scientific << std::setprecision(1) << r.max_abs_err << " err"
                  << " |" << std::endl;
    };

    std::cout << "| Size | BSGS | Rotations | Baby rot | MulPlain | Add | Giant rot | Rescale | Total | MaxErr |" << std::endl;
    print_row(r1);
    print_row(r2);
    print_row(r3);
    print_row(r4);

    // Comparison with naive (from exp-039)
    std::cout << "\n============================================================" << std::endl;
    std::cout << "COMPARISON WITH NAIVE (Exp-039 numbers)" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::fixed << std::setprecision(1);

    // Naive baseline from exp-039:
    // 1024x1024: 204.6 ms (mulplain only, no rotation sum)
    // Estimated with rotation sum: 204.6 + 1024 * 10 * 0.17 = 204.6 + 1740.8 = ~1945 ms
    // 1024x3072: 616.5 ms (mulplain only)
    // Estimated with rotation sum: 616.5 + 3072 * 10 * 0.17 = 616.5 + 5222.4 = ~5839 ms
    double naive_1024_mulonly = 204.6;
    double naive_1024_estimated = 204.6 + 1024 * 10 * 0.174;  // rotation @ 0.174ms
    double naive_3072_mulonly = 616.5;
    double naive_3072_estimated = 616.5 + 3072 * 10 * 0.174;

    std::cout << "1024x1024:" << std::endl;
    std::cout << "  Naive (mulplain only):     " << naive_1024_mulonly << " ms" << std::endl;
    std::cout << "  Naive (est. with rotsum):  " << naive_1024_estimated << " ms" << std::endl;
    std::cout << "  BSGS:                      " << r3.gemm_total_ms << " ms" << std::endl;
    std::cout << "  Speedup vs naive-mulonly:   " << naive_1024_mulonly / r3.gemm_total_ms << "x" << std::endl;
    std::cout << "  Speedup vs naive-full:      " << naive_1024_estimated / r3.gemm_total_ms << "x" << std::endl;

    std::cout << "\n1024x3072:" << std::endl;
    std::cout << "  Naive (mulplain only):     " << naive_3072_mulonly << " ms" << std::endl;
    std::cout << "  Naive (est. with rotsum):  " << naive_3072_estimated << " ms" << std::endl;
    std::cout << "  BSGS:                      " << r4.gemm_total_ms << " ms" << std::endl;
    std::cout << "  Speedup vs naive-mulonly:   " << naive_3072_mulonly / r4.gemm_total_ms << "x" << std::endl;
    std::cout << "  Speedup vs naive-full:      " << naive_3072_estimated / r4.gemm_total_ms << "x" << std::endl;

    // =====================================================
    // Cost model for Qwen3-0.6B
    // =====================================================
    std::cout << "\n============================================================" << std::endl;
    std::cout << "QWEN3-0.6B COST MODEL (BSGS)" << std::endl;
    std::cout << "============================================================" << std::endl;

    // Per-output-ct cost from measured data
    double cost_1024x1024_per_ct = r3.gemm_total_ms / r3.num_output_cts;  // 1 ct
    double cost_1024x3072_per_ct = r4.gemm_total_ms / r4.num_output_cts;  // 3 cts

    // For different GEMM sizes:
    // QKV: [1,1024] x [1024,3072] -> ceil(3072/1024) = 3 output cts
    int qkv_cts = (3072 + 1024 - 1) / 1024;
    // Note: baby-step rotations are shared across output chunks
    double qkv_baby_rot = r4.gemm_baby_rot_ms;  // Measured directly from 1024x3072 test
    double qkv_rest = r4.gemm_total_ms - r4.gemm_baby_rot_ms;
    double qkv_ms = r4.gemm_total_ms;

    // O: [1,1024] x [1024,1024] -> 1 output ct
    double o_ms = r3.gemm_total_ms;

    // Gate+Up: [1,1024] x [1024,6144] -> ceil(6144/1024) = 6 output cts
    int gate_up_cts = (6144 + 1024 - 1) / 1024;
    // Estimate: baby_step cost (shared) + 6 * per-ct cost for giant step + mulplain + add
    // Per-ct cost from the 1024x3072 test (excl baby step): (total - baby_rot) / num_cts
    double per_ct_excl_baby = (r4.gemm_total_ms - r4.gemm_baby_rot_ms) / r4.num_output_cts;
    double gate_up_ms = r4.gemm_baby_rot_ms + gate_up_cts * per_ct_excl_baby;

    // Down: [1,3072] x [3072,1024] -> ceil(1024/3072) = 1 output ct
    // NOTE: d_in=3072, baby_step=ceil(sqrt(3072))=56, giant_step=ceil(3072/56)=55
    // Total rotations: 55 + 54 = 109
    // Estimated time: scale from 1024x1024 by ratio of (baby_step+giant_step)
    int down_baby = (int)std::ceil(std::sqrt(3072.0));
    int down_giant = (3072 + down_baby - 1) / down_baby;
    int down_rots = (down_baby - 1) + (down_giant - 1);
    // Scale rotation time: 109/62 * rotation_portion of 1024x1024
    double rot_scale = (double)down_rots / (double)r3.total_rotations;
    double down_rot_ms = (r3.gemm_baby_rot_ms + r3.gemm_giant_rot_ms) * rot_scale;
    // Scale mulplain: 3072/1024 * mulplain time (3x more diagonals)
    double down_mulplain_ms = r3.gemm_mulplain_ms * (3072.0 / 1024.0);
    double down_add_ms = r3.gemm_add_ms * (3072.0 / 1024.0);
    double down_rescale_ms = r3.gemm_rescale_ms;  // 1 output ct
    double down_ms = down_rot_ms + down_mulplain_ms + down_add_ms + down_rescale_ms;

    // LM Head: [1,1024] x [1024,151936] -> ceil(151936/1024) = 149 output cts
    int lm_cts = (151936 + 1024 - 1) / 1024;
    double lm_ms = r4.gemm_baby_rot_ms + lm_cts * per_ct_excl_baby;

    double layer_ms = qkv_ms + o_ms + gate_up_ms + down_ms;
    double total_28_ms = 28.0 * layer_ms;

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "\nPer-layer GEMM times (BSGS):" << std::endl;
    std::cout << "  QKV [1024->3072]:     " << qkv_ms << " ms  (" << qkv_cts << " output cts, "
              << (r4.baby_step - 1 + (r4.giant_step - 1) * qkv_cts) << " rotations)" << std::endl;
    std::cout << "  O [1024->1024]:       " << o_ms << " ms  (" << r3.num_output_cts << " output ct, "
              << r3.total_rotations << " rotations)" << std::endl;
    std::cout << "  Gate+Up [1024->6144]: " << gate_up_ms << " ms  (" << gate_up_cts << " output cts, est. "
              << ((r3.baby_step - 1) + (r3.giant_step - 1) * gate_up_cts) << " rotations)" << std::endl;
    std::cout << "  Down [3072->1024]:    " << down_ms << " ms  (1 output ct, est. "
              << down_rots << " rotations, d_in=3072)" << std::endl;
    std::cout << "  Per layer total:      " << layer_ms << " ms" << std::endl;

    std::cout << "\n28-layer total:         " << total_28_ms << " ms = "
              << total_28_ms / 1000.0 << " s" << std::endl;
    std::cout << "GEMM throughput:        " << 1000.0 / total_28_ms << " tok/s" << std::endl;

    std::cout << "\nLM Head [1024->151936]: " << lm_ms << " ms = "
              << lm_ms / 1000.0 << " s  (" << lm_cts << " output cts)" << std::endl;

    // Comparison with naive cost model from exp-039
    double naive_layer_ms = 19912.0;  // from exp-039
    double naive_28_ms = 557543.0;
    std::cout << "\n--- Comparison with exp-039 naive cost model ---" << std::endl;
    std::cout << "Naive per-layer:  " << naive_layer_ms << " ms" << std::endl;
    std::cout << "BSGS per-layer:   " << layer_ms << " ms" << std::endl;
    std::cout << "Speedup:          " << naive_layer_ms / layer_ms << "x" << std::endl;
    std::cout << "Naive 28-layer:   " << naive_28_ms / 1000.0 << " s" << std::endl;
    std::cout << "BSGS 28-layer:    " << total_28_ms / 1000.0 << " s" << std::endl;
    std::cout << "Speedup:          " << naive_28_ms / total_28_ms << "x" << std::endl;

    std::cout << "\n============================================================" << std::endl;
    std::cout << "NOTES" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "1. BSGS reduces rotation count from O(d_in * d_out) to" << std::endl;
    std::cout << "   O(2*sqrt(d_in) + (d_out/d_in - 1) * sqrt(d_in))" << std::endl;
    std::cout << "   For 1024x1024: 62 vs 10240 rotations = 165x fewer" << std::endl;
    std::cout << "2. Diagonal encoding packs d_in output values per ciphertext" << std::endl;
    std::cout << "   (vs 1 output per ciphertext in naive method)" << std::endl;
    std::cout << "3. Baby-step rotations are computed once and reused across" << std::endl;
    std::cout << "   all output chunks and all giant steps." << std::endl;
    std::cout << "4. Offline cost (diagonal encoding) is not included in" << std::endl;
    std::cout << "   online GEMM time, as weights are fixed during inference." << std::endl;
    std::cout << "5. For d_out > d_in, we produce ceil(d_out/d_in) output" << std::endl;
    std::cout << "   ciphertexts, each containing d_in output values." << std::endl;

    return 0;
}
