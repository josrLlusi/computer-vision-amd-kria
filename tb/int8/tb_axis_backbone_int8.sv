`timescale 1ns / 1ps
// ==========================================================================
// tb_axis_backbone_int8.sv - Uji axis_backbone_int8 seperti dipakai AXI DMA
//
// Data dari: python scripts/int8/ekstrak_uji_int8.py --mode chain ...
//   i8_input.hex (3 byte per piksel), i8_gold.hex (P3), i8_gold2.hex (layer 5),
//   tb_cfg_int8.svh (TB8_IN_W = IMG).
// Sumber mengirim 1 word per piksel dengan jeda acak (+BUBBLE=%); dua penerima
// masing-masing menahan acak (+BACKPRESSURE=%). Diperiksa: semua byte sama
// dengan golden dan TLAST tepat di word terakhir tiap frame.
// ==========================================================================
module axis_i8_sink #(
    parameter int N_PIX     = 16,
    parameter     GOLD_FILE = "i8_gold.hex",
    parameter     NAME      = "p3"
)(
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] tdata,
    input  logic        tvalid,
    output logic        tready,
    input  logic        tlast,
    input  logic        report,
    output int          words,
    output int          mis,
    output int          last_err
);
    localparam int WPP = 32;   // word per piksel (128 saluran int8)
    logic [7:0] gold [0:N_PIX*128-1];
    int bp = 0, frames = 1;

    initial begin
        void'($value$plusargs("BACKPRESSURE=%d", bp));
        void'($value$plusargs("FRAMES=%d", frames));
        $readmemh(GOLD_FILE, gold);
        words = 0; mis = 0; last_err = 0;
    end

    always @(posedge clk) begin
        if (!rst_n) tready <= 0;
        else        tready <= ($urandom_range(99) >= bp);
    end

    always @(posedge clk) begin
        if (rst_n && tvalid && tready) begin
            automatic int w   = words % (N_PIX * WPP);
            automatic bit end_frame = (w == N_PIX * WPP - 1);
            for (int b = 0; b < 4; b++) begin
                if (tdata[b*8 +: 8] !== gold[w*4 + b]) begin
                    if (mis < 8)
                        $display("  MISMATCH [%s] frame=%0d piksel=%0d saluran=%0d : RTL=%0d GOLD=%0d",
                                 NAME, words / (N_PIX * WPP), w / WPP, (w % WPP) * 4 + b,
                                 $signed(tdata[b*8 +: 8]), $signed(gold[w*4 + b]));
                    mis++;
                end
            end
            if (tlast !== end_frame) begin
                if (last_err < 4) $display("  TLAST SALAH [%s] word %0d", NAME, words);
                last_err++;
            end
            words++;
        end
    end

    always @(posedge report)
        $display("  [%s] word diterima %0d / %0d, mismatch %0d, TLAST salah %0d",
                 NAME, words, frames * N_PIX * WPP, mis, last_err);
endmodule

module tb_axis_backbone_int8;
    `include "tb_cfg_int8.svh"
    localparam int IMG  = TB8_IN_W;
    localparam int N_IN = IMG * IMG;
    localparam int N_P3 = (IMG / 8) * (IMG / 8);
    localparam int N_L5 = (IMG / 16) * (IMG / 16);

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic [31:0] s_tdata;  logic s_tvalid, s_tready;
    logic [31:0] p3_tdata; logic p3_tvalid, p3_tready, p3_tlast;
    logic [31:0] l5_tdata; logic l5_tvalid, l5_tready, l5_tlast;
    int p3_words, p3_mis, p3_lerr, l5_words, l5_mis, l5_lerr;
    logic report = 0;
    int bubble = 0, frames = 1;
    longint cycles = 0;
    always @(posedge clk) if (rst_n) cycles++;

    axis_backbone_int8 #(.IMG(IMG)) dut (
        .aclk(clk), .aresetn(rst_n),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready), .s_axis_tlast(1'b0),
        .m_axis_p3_tdata(p3_tdata), .m_axis_p3_tvalid(p3_tvalid), .m_axis_p3_tready(p3_tready), .m_axis_p3_tlast(p3_tlast),
        .m_axis_l5_tdata(l5_tdata), .m_axis_l5_tvalid(l5_tvalid), .m_axis_l5_tready(l5_tready), .m_axis_l5_tlast(l5_tlast));

    axis_i8_sink #(.N_PIX(N_P3), .GOLD_FILE("i8_gold.hex"),  .NAME("p3")) u_p3 (
        .clk, .rst_n, .tdata(p3_tdata), .tvalid(p3_tvalid), .tready(p3_tready), .tlast(p3_tlast),
        .report, .words(p3_words), .mis(p3_mis), .last_err(p3_lerr));
    axis_i8_sink #(.N_PIX(N_L5), .GOLD_FILE("i8_gold2.hex"), .NAME("l5")) u_l5 (
        .clk, .rst_n, .tdata(l5_tdata), .tvalid(l5_tvalid), .tready(l5_tready), .tlast(l5_tlast),
        .report, .words(l5_words), .mis(l5_mis), .last_err(l5_lerr));

    logic [7:0] in_mem [0:N_IN*3-1];
    initial begin
        void'($value$plusargs("BUBBLE=%d", bubble));
        void'($value$plusargs("FRAMES=%d", frames));
        $readmemh("i8_input.hex", in_mem);
        s_tvalid = 0; s_tdata = '0;
        repeat (30) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        for (int f = 0; f < frames; f++)
            for (int p = 0; p < N_IN; p++) begin
                while ($urandom_range(99) < bubble) begin
                    s_tvalid <= 0;
                    @(posedge clk);
                end
                s_tdata  <= {8'h00, in_mem[p*3+2], in_mem[p*3+1], in_mem[p*3]};
                s_tvalid <= 1;
                @(posedge clk);
                while (!s_tready) @(posedge clk);
            end
        s_tvalid <= 0;
    end

    initial begin
        longint idle, last;
        bit ok;
        idle = 0; last = -1;
        wait (rst_n);
        while (!(p3_words >= frames * N_P3 * 32 && l5_words >= frames * N_L5 * 32) && idle < 2_000_000) begin
            @(posedge clk);
            if (p3_words + l5_words != last) begin last = p3_words + l5_words; idle = 0; end
            else idle++;
        end
        repeat (10) @(posedge clk);
        $display("==================================================");
        $display(" tb_axis_backbone_int8: %0dx%0d, %0d frame, BUBBLE=%0d%%", IMG, IMG, frames, bubble);
        if (idle >= 2_000_000) $display("ERROR: WATCHDOG - tidak ada keluaran selama 2 juta siklus");
        report = 1;
        #1;
        ok = p3_words == frames * N_P3 * 32 && l5_words == frames * N_L5 * 32 &&
             p3_mis == 0 && l5_mis == 0 && p3_lerr == 0 && l5_lerr == 0;
        $display("  Siklus clock : %0d", cycles);
        $display("  STATUS: %s", ok ? "LULUS (bit-exact, TLAST benar)" : "GAGAL");
        $display("==================================================");
        $stop;
    end
endmodule
