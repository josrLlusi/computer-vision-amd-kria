// ==========================================================================
// axis_backbone_int8.v - backbone_l0_l5_int8 dengan antarmuka AXI-Stream 32-bit
//
//   DMA0 MM2S --> s_axis      (1 word per piksel: [7:0]=R, [15:8]=G, [23:16]=B, int8)
//   DMA0 S2MM <-- m_axis_p3   (P3 / layer 4: 32 word per piksel = 128 saluran int8,
//                              saluran 0 di byte terendah word pertama; TLAST akhir frame)
//   DMA1 S2MM <-- m_axis_l5   (layer 5: format sama, IMG/16 x IMG/16)
//
// Kedua keluaran harus diterima bersamaan (backbone berhenti bila salah satu
// tidak diambil), jadi kedua S2MM dimulai sebelum MM2S.
// Ditulis dalam Verilog-2001 supaya bisa dipakai sebagai module reference.
// ==========================================================================
module axis_backbone_int8 #(
    parameter integer IMG      = 640,
    parameter         FILE_DIR = ""
)(
    input  wire        aclk,
    input  wire        aresetn,

    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    output wire [31:0] m_axis_p3_tdata,
    output wire        m_axis_p3_tvalid,
    input  wire        m_axis_p3_tready,
    output wire        m_axis_p3_tlast,

    output wire [31:0] m_axis_l5_tdata,
    output wire        m_axis_l5_tvalid,
    input  wire        m_axis_l5_tready,
    output wire        m_axis_l5_tlast
);
    wire [1023:0] p3_data, l5_data;
    wire          p3_valid, p3_ready, l5_valid, l5_ready;

    backbone_l0_l5_int8 #(.IMG(IMG), .FILE_DIR(FILE_DIR)) u_bb (
        .clk(aclk), .rst_n(aresetn),
        .pixel_in(s_axis_tdata[23:0]), .valid_in(s_axis_tvalid), .ready_in(s_axis_tready),
        .p3_data(p3_data), .p3_valid(p3_valid), .p3_ready(p3_ready),
        .l5_data(l5_data), .l5_valid(l5_valid), .l5_ready(l5_ready));

    axis_unpack #(.N(32), .BEATS_PER_FRAME((IMG / 8) * (IMG / 8))) u_p3 (
        .aclk(aclk), .aresetn(aresetn),
        .in_data(p3_data), .in_valid(p3_valid), .in_ready(p3_ready),
        .m_axis_tdata(m_axis_p3_tdata), .m_axis_tvalid(m_axis_p3_tvalid),
        .m_axis_tready(m_axis_p3_tready), .m_axis_tlast(m_axis_p3_tlast));

    axis_unpack #(.N(32), .BEATS_PER_FRAME((IMG / 16) * (IMG / 16))) u_l5 (
        .aclk(aclk), .aresetn(aresetn),
        .in_data(l5_data), .in_valid(l5_valid), .in_ready(l5_ready),
        .m_axis_tdata(m_axis_l5_tdata), .m_axis_tvalid(m_axis_l5_tvalid),
        .m_axis_tready(m_axis_l5_tready), .m_axis_tlast(m_axis_l5_tlast));
endmodule
