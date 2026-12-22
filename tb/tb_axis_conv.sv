`timescale 1ns / 1ps
// ==========================================================================
// tb_axis_conv.sv - Testbench self-checking untuk axis_conv_kxk (AXI-Stream)
//
// Data dari scripts/ekstrak_uji_backbone.py --mode conv (tb_cfg.svh, tb_input.hex,
// gold_o1.hex, U.w.hex, U.b.hex). Input dikirim sebagai stream 32-bit dengan
// jeda acak (+BUBBLE=%), keluaran ditahan acak (+BACKPRESSURE=%), beberapa
// frame (+FRAMES=n). Yang dicek: semua word sama persis dengan golden, dan
// TLAST tepat di word terakhir setiap frame.
// ==========================================================================
module tb_axis_conv;
    `include "tb_cfg.svh"

    localparam int N_IN  = TB_IN_W * TB_IN_H * TB_IN_CH;    // word masuk per frame
    localparam int N_OUT = TB_O1_W * TB_O1_H * TB_O1_CH;    // word keluar per frame

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic [31:0] s_tdata;  logic s_tvalid, s_tready, s_tlast;
    logic [31:0] m_tdata;  logic m_tvalid, m_tready, m_tlast;

    axis_conv_kxk #(
        .IMAGE_WIDTH(TB_IN_W), .IMAGE_HEIGHT(TB_IN_H),
        .IN_CHANNELS(TB_IN_CH), .OUT_CHANNELS(TB_O1_CH),
        .KERNEL(TB_K), .STRIDE(TB_S), .PAR_IC(TB_PIC), .PAR_OC(TB_POC),
        .WEIGHT_FILE("U.w.hex"), .BIAS_FILE("U.b.hex"), .SIGMOID_FILE("sigmoid_lut.hex")
    ) dut (
        .aclk(clk), .aresetn(rst_n),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready), .s_axis_tlast(s_tlast),
        .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready), .m_axis_tlast(m_tlast));

    logic [31:0] in_mem   [0:N_IN-1];
    logic [31:0] gold_mem [0:N_OUT-1];

    int bubble = 0, backpressure = 0, frames = 1;
    int rcv = 0, mis = 0, last_err = 0, tx_done = 0;

    // ---------------- sumber (meniru AXI DMA MM2S) ----------------
    initial begin
        void'($value$plusargs("BUBBLE=%d", bubble));
        void'($value$plusargs("BACKPRESSURE=%d", backpressure));
        void'($value$plusargs("FRAMES=%d", frames));
        $readmemh("tb_input.hex", in_mem);
        $readmemh("gold_o1.hex", gold_mem);

        s_tvalid = 0; s_tdata = 0; s_tlast = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        for (int f = 0; f < frames; f++) begin
            for (int i = 0; i < N_IN; i++) begin
                while ($urandom_range(99) < bubble) begin
                    s_tvalid <= 0;
                    @(posedge clk);
                end
                s_tvalid <= 1;
                s_tdata  <= in_mem[i];
                s_tlast  <= (i == N_IN - 1);
                @(posedge clk);
                while (!s_tready) @(posedge clk);
            end
        end
        s_tvalid <= 0;
        s_tlast  <= 0;
        tx_done = 1;
    end

    // ---------------- penerima (meniru AXI DMA S2MM) ----------------
    always @(posedge clk) begin
        if (!rst_n) m_tready <= 0;
        else        m_tready <= ($urandom_range(99) >= backpressure);
    end

    always @(posedge clk) begin
        if (rst_n && m_tvalid && m_tready) begin
            automatic int k = rcv % N_OUT;
            automatic bit want_last = (k == N_OUT - 1);
            if (m_tdata !== gold_mem[k]) begin
                if (mis < 10)
                    $display("  MISMATCH frame=%0d word=%0d : RTL=%08x GOLD=%08x", rcv / N_OUT, k, m_tdata, gold_mem[k]);
                mis++;
            end
            if (m_tlast !== want_last) begin
                if (last_err < 10)
                    $display("  TLAST salah pada frame=%0d word=%0d (dapat %0b, harusnya %0b)", rcv / N_OUT, k, m_tlast, want_last);
                last_err++;
            end
            rcv++;
        end
    end

    // ---------------- penutup ----------------
    initial begin
        int limit;
        limit = 0;
        wait (rst_n);
        while (rcv < frames * N_OUT && limit < 50_000_000) begin
            @(posedge clk);
            limit++;
        end
        repeat (20) @(posedge clk);
        $display("==================================================");
        $display(" tb_axis_conv: %0dx%0dx%0d -> %0dx%0dx%0d, K=%0d S=%0d, %0d frame",
                 TB_IN_W, TB_IN_H, TB_IN_CH, TB_O1_W, TB_O1_H, TB_O1_CH, TB_K, TB_S, frames);
        $display("  BUBBLE=%0d%% BACKPRESSURE=%0d%%", bubble, backpressure);
        $display("  word diterima %0d / %0d, mismatch %0d, TLAST salah %0d", rcv, frames * N_OUT, mis, last_err);
        if (rcv == frames * N_OUT && mis == 0 && last_err == 0)
            $display("  STATUS: LULUS (bit-exact, TLAST benar)");
        else
            $display("  STATUS: GAGAL");
        $display("==================================================");
        $stop;
    end
endmodule
