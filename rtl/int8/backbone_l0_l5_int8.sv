`timescale 1ns / 1ps
// ============================================================================
// backbone_l0_l5_int8.sv - Backbone YOLO26n layer 0..5 versi INT8,
//                          padanan rtl/backbone_l0_l5.sv (Q16.16).
//
//   input 3ch IMGxIMG (int8)
//     L0 Conv 3x3/2   3 ->  16   (IMG   -> IMG/2)
//     L1 Conv 3x3/2  16 ->  32   (IMG/2 -> IMG/4)
//     L2 C3k2        32 ->  64   (IMG/4)
//     L3 Conv 3x3/2  64 ->  64   (IMG/4 -> IMG/8)
//     L4 C3k2        64 -> 128   (IMG/8)             --> p3_* (ke neck)
//     L5 Conv 3x3/2 128 -> 128   (IMG/8 -> IMG/16)   --> l5_* (ke layer 6)
//
// Skala dan zero point antar-layer tertanam di file bobot: LUT keluaran layer n
// menghasilkan int8 pada skala yang dipakai layer n+1 sebagai masukan.
// Keluaran layer 4 dipakai dua tujuan (P3 & layer 5), jadi beat L4 hanya
// diambil bila p3_ready DAN layer 5 siap.
//
// File (di FILE_DIR): L0i8.{w,b,m,s,lut,pad}.hex, L1i8.*, L3i8.*, L5i8.*,
//       L2i8.{cv1,m0.cv1,m0.cv2,cv2}.*, L4i8.*   (scripts/int8/ekstrak_uji_int8.py --mode chain)
// ============================================================================
module backbone_l0_l5_int8 #(
    parameter int IMG      = 640,   // lebar = tinggi citra masuk (kelipatan 16)
    parameter     FILE_DIR = ""     // folder file bobot, mis. "D:/data/" (akhiri dengan /)
)(
    input  logic clk,
    input  logic rst_n,

    input  logic [(3*8)-1:0]   pixel_in,
    input  logic               valid_in,
    output logic               ready_in,

    output logic [(128*8)-1:0] p3_data,     // keluaran layer 4 (P3/8), 128 ch, IMG/8
    output logic               p3_valid,
    input  logic               p3_ready,

    output logic [(128*8)-1:0] l5_data,     // keluaran layer 5 (P4/16), 128 ch, IMG/16
    output logic               l5_valid,
    input  logic               l5_ready
);
    logic [(16*8)-1:0]  s0;  logic v0, r0;
    logic [(32*8)-1:0]  s1;  logic v1, r1;
    logic [(64*8)-1:0]  s2;  logic v2, r2;
    logic [(64*8)-1:0]  s3;  logic v3, r3;
    logic [(128*8)-1:0] s4;  logic v4, r4, r5_in;

    // L0
    conv_kxk_int8 #(.IMAGE_WIDTH(IMG), .IMAGE_HEIGHT(IMG), .IN_CHANNELS(3), .OUT_CHANNELS(16),
                    .KERNEL(3), .STRIDE(2), .PAR_IC(3), .PAR_OC(2),
                    .WEIGHT_FILE({FILE_DIR, "L0i8.w.hex"}), .BIAS_FILE({FILE_DIR, "L0i8.b.hex"}), .MULT_FILE({FILE_DIR, "L0i8.m.hex"}),
                    .SHIFT_FILE({FILE_DIR, "L0i8.s.hex"}), .ACT_LUT_FILE({FILE_DIR, "L0i8.lut.hex"}),
                    .PAD_FILE({FILE_DIR, "L0i8.pad.hex"}))
    u_l0 (.clk, .rst_n, .pixel_in(pixel_in), .valid_in(valid_in), .ready_in(ready_in),
          .pixel_out(s0), .valid_out(v0), .ready_out(r0));

    // L1
    conv_kxk_int8 #(.IMAGE_WIDTH(IMG/2), .IMAGE_HEIGHT(IMG/2), .IN_CHANNELS(16), .OUT_CHANNELS(32),
                    .KERNEL(3), .STRIDE(2), .PAR_IC(4), .PAR_OC(2),
                    .WEIGHT_FILE({FILE_DIR, "L1i8.w.hex"}), .BIAS_FILE({FILE_DIR, "L1i8.b.hex"}), .MULT_FILE({FILE_DIR, "L1i8.m.hex"}),
                    .SHIFT_FILE({FILE_DIR, "L1i8.s.hex"}), .ACT_LUT_FILE({FILE_DIR, "L1i8.lut.hex"}),
                    .PAD_FILE({FILE_DIR, "L1i8.pad.hex"}))
    u_l1 (.clk, .rst_n, .pixel_in(s0), .valid_in(v0), .ready_in(r0),
          .pixel_out(s1), .valid_out(v1), .ready_out(r1));

    // L2 C3k2
    c3k2_int8 #(.IMAGE_WIDTH(IMG/4), .IMAGE_HEIGHT(IMG/4), .C1(32), .C2(64), .C(16), .CB(8),
                .P_CV1_IC(8), .P_CV1_OC(2), .P_M1_IC(4), .P_M1_OC(1),
                .P_M2_IC(4),  .P_M2_OC(1),  .P_CV2_IC(16), .P_CV2_OC(4),
                .PREFIX({FILE_DIR, "L2i8"}))
    u_l2 (.clk, .rst_n, .pixel_in(s1), .valid_in(v1), .ready_in(r1),
          .pixel_out(s2), .valid_out(v2), .ready_out(r2));

    // L3
    conv_kxk_int8 #(.IMAGE_WIDTH(IMG/4), .IMAGE_HEIGHT(IMG/4), .IN_CHANNELS(64), .OUT_CHANNELS(64),
                    .KERNEL(3), .STRIDE(2), .PAR_IC(8), .PAR_OC(2),
                    .WEIGHT_FILE({FILE_DIR, "L3i8.w.hex"}), .BIAS_FILE({FILE_DIR, "L3i8.b.hex"}), .MULT_FILE({FILE_DIR, "L3i8.m.hex"}),
                    .SHIFT_FILE({FILE_DIR, "L3i8.s.hex"}), .ACT_LUT_FILE({FILE_DIR, "L3i8.lut.hex"}),
                    .PAD_FILE({FILE_DIR, "L3i8.pad.hex"}))
    u_l3 (.clk, .rst_n, .pixel_in(s2), .valid_in(v2), .ready_in(r2),
          .pixel_out(s3), .valid_out(v3), .ready_out(r3));

    // L4 C3k2
    c3k2_int8 #(.IMAGE_WIDTH(IMG/8), .IMAGE_HEIGHT(IMG/8), .C1(64), .C2(128), .C(32), .CB(16),
                .P_CV1_IC(4), .P_CV1_OC(4), .P_M1_IC(2), .P_M1_OC(1),
                .P_M2_IC(2),  .P_M2_OC(1),  .P_CV2_IC(8), .P_CV2_OC(8),
                .PREFIX({FILE_DIR, "L4i8"}))
    u_l4 (.clk, .rst_n, .pixel_in(s3), .valid_in(v3), .ready_in(r3),
          .pixel_out(s4), .valid_out(v4), .ready_out(r4));

    // Fork L4 -> P3 (neck) & L5
    assign p3_data  = s4;
    assign p3_valid = v4 && r5_in;
    assign r4       = p3_ready && r5_in;

    // L5
    conv_kxk_int8 #(.IMAGE_WIDTH(IMG/8), .IMAGE_HEIGHT(IMG/8), .IN_CHANNELS(128), .OUT_CHANNELS(128),
                    .KERNEL(3), .STRIDE(2), .PAR_IC(8), .PAR_OC(2),
                    .WEIGHT_FILE({FILE_DIR, "L5i8.w.hex"}), .BIAS_FILE({FILE_DIR, "L5i8.b.hex"}), .MULT_FILE({FILE_DIR, "L5i8.m.hex"}),
                    .SHIFT_FILE({FILE_DIR, "L5i8.s.hex"}), .ACT_LUT_FILE({FILE_DIR, "L5i8.lut.hex"}),
                    .PAD_FILE({FILE_DIR, "L5i8.pad.hex"}))
    u_l5 (.clk, .rst_n, .pixel_in(s4), .valid_in(v4 && p3_ready), .ready_in(r5_in),
          .pixel_out(l5_data), .valid_out(l5_valid), .ready_out(l5_ready));

endmodule
