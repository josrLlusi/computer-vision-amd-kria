`timescale 1ns / 1ps
// ============================================================================
// c3k2_int8.sv - Blok C3k2 YOLO26 versi INT8 (c3k=False, n=1 Bottleneck,
//                shortcut=True), padanan rtl/c3k2.sv (Q16.16).
//
//   a        = cv1(x)                      Conv 1x1  C1 -> 2C
//   y0, y1   = chunk(a, 2)                 y0 = saluran 0..C-1, y1 = C..2C-1
//   z        = y1 + m.cv2(m.cv1(y1))       Bottleneck: Conv 3x3 s1 C->CB, CB->C, + residual
//   out      = cv2(cat[y0, y1, z])         Conv 1x1  3C -> C2
//
// Skala: keluaran cv1, keluaran m.cv2, dan z memakai SATU skala dan SATU zero
// point yang sama (s_a, z_a; x_f = (x_q - z_a) * s_a). Karena itu residual cukup
// z = sat8(y1 + u - z_a), dan concat [y0, y1, z] langsung masuk cv2 tanpa
// requant. Skala bersama ini diatur lewat LUT keluaran tiap Conv. z_a dibaca dari
// {PREFIX}.m0.cv1.pad.hex (padding m.cv1 = zero point y1 = z_a).
//
// Streaming tanpa frame buffer, sama dengan c3k2.sv: (y0, y1) ditahan di
// stream_fifo selama Bottleneck menghitung.
//
// File (lihat conv_kxk_int8.sv): {PREFIX}.{cv1,m0.cv1,m0.cv2,cv2}.{w,b,m,s,lut,pad}.hex
// ============================================================================
module c3k2_int8 #(
    parameter int IMAGE_WIDTH  = 160,
    parameter int IMAGE_HEIGHT = 160,
    parameter int C1           = 32,
    parameter int C2           = 64,
    parameter int C            = 16,
    parameter int CB           = 8,
    parameter int P_CV1_IC = 8,  parameter int P_CV1_OC = 2,
    parameter int P_M1_IC  = 4,  parameter int P_M1_OC  = 1,
    parameter int P_M2_IC  = 4,  parameter int P_M2_OC  = 1,
    parameter int P_CV2_IC = 16, parameter int P_CV2_OC = 4,
    parameter int FIFO_DEPTH   = 2 * (IMAGE_WIDTH + 2) + 16,
    parameter     PREFIX       = "L2i8"
)(
    input  logic clk,
    input  logic rst_n,

    input  logic [(C1*8)-1:0] pixel_in,
    input  logic              valid_in,
    output logic              ready_in,

    output logic [(C2*8)-1:0] pixel_out,
    output logic              valid_out,
    input  logic              ready_out
);

    // ---------------- cv1: Conv 1x1  C1 -> 2C ----------------
    logic [(2*C*8)-1:0] a_data;
    logic               a_valid, a_ready;

    conv_kxk_int8 #(
        .IMAGE_WIDTH(IMAGE_WIDTH), .IMAGE_HEIGHT(IMAGE_HEIGHT),
        .IN_CHANNELS(C1), .OUT_CHANNELS(2*C), .KERNEL(1), .STRIDE(1),
        .PAR_IC(P_CV1_IC), .PAR_OC(P_CV1_OC),
        .WEIGHT_FILE({PREFIX, ".cv1.w.hex"}), .BIAS_FILE({PREFIX, ".cv1.b.hex"}),
        .MULT_FILE({PREFIX, ".cv1.m.hex"}),   .SHIFT_FILE({PREFIX, ".cv1.s.hex"}),
        .ACT_LUT_FILE({PREFIX, ".cv1.lut.hex"}), .PAD_FILE({PREFIX, ".cv1.pad.hex"})
    ) u_cv1 (
        .clk, .rst_n,
        .pixel_in(pixel_in), .valid_in(valid_in), .ready_in(ready_in),
        .pixel_out(a_data), .valid_out(a_valid), .ready_out(a_ready)
    );

    // ---------------- Fork: a -> FIFO (y0,y1) dan -> Bottleneck (y1) ----------------
    logic               fifo_in_ready, b_in_ready;
    logic [(2*C*8)-1:0] q_data;
    logic               q_valid, q_ready;

    assign a_ready = fifo_in_ready && b_in_ready;

    stream_fifo #(.WIDTH(2*C*8), .DEPTH(FIFO_DEPTH)) u_fifo (
        .clk, .rst_n,
        .in_data(a_data), .in_valid(a_valid && b_in_ready), .in_ready(fifo_in_ready),
        .out_data(q_data), .out_valid(q_valid), .out_ready(q_ready)
    );

    // ---------------- Bottleneck: Conv 3x3 s1 C->CB, CB->C ----------------
    logic [(CB*8)-1:0] t_data;
    logic              t_valid, t_ready;
    logic [(C*8)-1:0]  u_data;
    logic              u_valid, u_ready;

    conv_kxk_int8 #(
        .IMAGE_WIDTH(IMAGE_WIDTH), .IMAGE_HEIGHT(IMAGE_HEIGHT),
        .IN_CHANNELS(C), .OUT_CHANNELS(CB), .KERNEL(3), .STRIDE(1),
        .PAR_IC(P_M1_IC), .PAR_OC(P_M1_OC),
        .WEIGHT_FILE({PREFIX, ".m0.cv1.w.hex"}), .BIAS_FILE({PREFIX, ".m0.cv1.b.hex"}),
        .MULT_FILE({PREFIX, ".m0.cv1.m.hex"}),   .SHIFT_FILE({PREFIX, ".m0.cv1.s.hex"}),
        .ACT_LUT_FILE({PREFIX, ".m0.cv1.lut.hex"}), .PAD_FILE({PREFIX, ".m0.cv1.pad.hex"})
    ) u_m_cv1 (
        .clk, .rst_n,
        .pixel_in(a_data[(2*C*8)-1 : C*8]),             // y1
        .valid_in(a_valid && fifo_in_ready), .ready_in(b_in_ready),
        .pixel_out(t_data), .valid_out(t_valid), .ready_out(t_ready)
    );

    conv_kxk_int8 #(
        .IMAGE_WIDTH(IMAGE_WIDTH), .IMAGE_HEIGHT(IMAGE_HEIGHT),
        .IN_CHANNELS(CB), .OUT_CHANNELS(C), .KERNEL(3), .STRIDE(1),
        .PAR_IC(P_M2_IC), .PAR_OC(P_M2_OC),
        .WEIGHT_FILE({PREFIX, ".m0.cv2.w.hex"}), .BIAS_FILE({PREFIX, ".m0.cv2.b.hex"}),
        .MULT_FILE({PREFIX, ".m0.cv2.m.hex"}),   .SHIFT_FILE({PREFIX, ".m0.cv2.s.hex"}),
        .ACT_LUT_FILE({PREFIX, ".m0.cv2.lut.hex"}), .PAD_FILE({PREFIX, ".m0.cv2.pad.hex"})
    ) u_m_cv2 (
        .clk, .rst_n,
        .pixel_in(t_data), .valid_in(t_valid), .ready_in(t_ready),
        .pixel_out(u_data), .valid_out(u_valid), .ready_out(u_ready)
    );

    // ---------------- Join: residual (saturasi int8) + concat [y0, y1, z] ----------------
    logic        [7:0] za_mem [0:0];
    logic signed [7:0] z_a;
    initial $readmemh({PREFIX, ".m0.cv1.pad.hex"}, za_mem);
    assign z_a = za_mem[0];

    logic [(3*C*8)-1:0] cat_data;
    logic               cat_valid, cat_ready;

    assign cat_valid = q_valid && u_valid;
    assign q_ready   = cat_ready && u_valid;
    assign u_ready   = cat_ready && q_valid;

    always_comb begin
        cat_data[(2*C*8)-1:0] = q_data;                                   // y0, y1
        for (int c = 0; c < C; c++) begin                                 // z = sat8(y1 + u - z_a)
            logic signed [9:0] s;
            s = 10'($signed(q_data[(C + c)*8 +: 8])) + 10'($signed(u_data[c*8 +: 8])) - 10'(z_a);
            if (s > 10'sd127)       cat_data[(2*C + c)*8 +: 8] = 8'sd127;
            else if (s < -10'sd128) cat_data[(2*C + c)*8 +: 8] = -8'sd128;
            else                    cat_data[(2*C + c)*8 +: 8] = s[7:0];
        end
    end

    // ---------------- cv2: Conv 1x1  3C -> C2 ----------------
    conv_kxk_int8 #(
        .IMAGE_WIDTH(IMAGE_WIDTH), .IMAGE_HEIGHT(IMAGE_HEIGHT),
        .IN_CHANNELS(3*C), .OUT_CHANNELS(C2), .KERNEL(1), .STRIDE(1),
        .PAR_IC(P_CV2_IC), .PAR_OC(P_CV2_OC),
        .WEIGHT_FILE({PREFIX, ".cv2.w.hex"}), .BIAS_FILE({PREFIX, ".cv2.b.hex"}),
        .MULT_FILE({PREFIX, ".cv2.m.hex"}),   .SHIFT_FILE({PREFIX, ".cv2.s.hex"}),
        .ACT_LUT_FILE({PREFIX, ".cv2.lut.hex"}), .PAD_FILE({PREFIX, ".cv2.pad.hex"})
    ) u_cv2 (
        .clk, .rst_n,
        .pixel_in(cat_data), .valid_in(cat_valid), .ready_in(cat_ready),
        .pixel_out(pixel_out), .valid_out(valid_out), .ready_out(ready_out)
    );

endmodule
