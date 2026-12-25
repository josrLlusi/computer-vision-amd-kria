// ==========================================================================
// axis_conv_kxk.v - conv_kxk dengan antarmuka AXI-Stream 32-bit
//
//   AXI DMA MM2S --> s_axis (32b) -> axis_pack -> conv_kxk -> axis_unpack -> m_axis (32b, TLAST) --> AXI DMA S2MM
//
// Ditulis dalam Verilog-2001 supaya bisa dipakai sebagai "module reference" di
// block design Vivado. Data masuk: piksel demi piksel, IN_CHANNELS word Q16.16
// per piksel (saluran 0 lebih dulu). Data keluar dengan urutan yang sama;
// TLAST menandai word terakhir setiap frame keluaran.
// ==========================================================================
module axis_conv_kxk #(
    parameter integer IMAGE_WIDTH  = 16,
    parameter integer IMAGE_HEIGHT = 16,
    parameter integer IN_CHANNELS  = 3,
    parameter integer OUT_CHANNELS = 16,
    parameter integer KERNEL       = 3,
    parameter integer STRIDE       = 2,
    parameter integer PAR_IC       = 1,
    parameter integer PAR_OC       = 1,
    parameter         WEIGHT_FILE  = "w.hex",
    parameter         BIAS_FILE    = "b.hex",
    parameter         SIGMOID_FILE = "sigmoid_lut.hex"
)(
    input  wire        aclk,
    input  wire        aresetn,

    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    output wire [31:0] m_axis_tdata,
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire        m_axis_tlast
);
    // Padding conv_kxk: (KERNEL-1)/2, sama dengan PyTorch untuk k=1 dan k=3
    localparam integer PAD   = (KERNEL - 1) / 2;
    localparam integer OUT_W = (IMAGE_WIDTH  + 2 * PAD - KERNEL) / STRIDE + 1;
    localparam integer OUT_H = (IMAGE_HEIGHT + 2 * PAD - KERNEL) / STRIDE + 1;

    wire [IN_CHANNELS*32-1:0]  in_data;
    wire                       in_valid, in_ready;
    wire [OUT_CHANNELS*32-1:0] out_data;
    wire                       out_valid, out_ready;

    axis_pack #(.N(IN_CHANNELS)) u_pack (
        .aclk(aclk), .aresetn(aresetn),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
        .out_data(in_data), .out_valid(in_valid), .out_ready(in_ready));

    conv_kxk #(
        .IMAGE_WIDTH(IMAGE_WIDTH), .IMAGE_HEIGHT(IMAGE_HEIGHT),
        .IN_CHANNELS(IN_CHANNELS), .OUT_CHANNELS(OUT_CHANNELS),
        .KERNEL(KERNEL), .STRIDE(STRIDE), .PAR_IC(PAR_IC), .PAR_OC(PAR_OC),
        .WEIGHT_FILE(WEIGHT_FILE), .BIAS_FILE(BIAS_FILE), .SIGMOID_FILE(SIGMOID_FILE)
    ) u_conv (
        .clk(aclk), .rst_n(aresetn),
        .pixel_in(in_data), .valid_in(in_valid), .ready_in(in_ready),
        .pixel_out(out_data), .valid_out(out_valid), .ready_out(out_ready));

    axis_unpack #(.N(OUT_CHANNELS), .BEATS_PER_FRAME(OUT_W * OUT_H)) u_unpack (
        .aclk(aclk), .aresetn(aresetn),
        .in_data(out_data), .in_valid(out_valid), .in_ready(out_ready),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast));
endmodule
