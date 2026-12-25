`timescale 1ns / 1ps
// ==========================================================================
// tb_int8.sv - Testbench self-checking untuk jalur INT8
//   TB8_MODE 0 : rtl/int8/conv_kxk_int8.sv
//   TB8_MODE 1 : rtl/int8/c3k2_int8.sv
//   TB8_MODE 2 : rtl/int8/backbone_l0_l5_int8.sv (out1 = P3/layer 4, out2 = layer 5)
//
// Data dari scripts/int8/ekstrak_uji_int8.py (tb_cfg_int8.svh, i8_*.hex).
// Input dikirim per piksel (semua saluran dalam satu beat) dengan jeda acak
// (+BUBBLE=%), keluaran ditahan acak (+BACKPRESSURE=%), beberapa frame
// (+FRAMES=n). Semua nilai keluaran harus sama persis dengan golden.
// ==========================================================================

// --------------------------------------------------------------------------
// Penerima: ready acak, bandingkan tiap beat dengan golden
// --------------------------------------------------------------------------
module i8_sink #(
    parameter int CH        = 16,
    parameter int N_PIX     = 16,
    parameter int OUT_W     = 4,
    parameter     GOLD_FILE = "i8_gold.hex",
    parameter     NAME      = "out1"
)(
    input  logic            clk,
    input  logic            rst_n,
    input  logic [CH*8-1:0] data,
    input  logic            valid,
    output logic            ready,
    input  logic            report,
    output int              beats,
    output int              mis
);
    logic [7:0] gold [0:N_PIX*CH-1];
    int backpressure = 0, frames = 1, maxdiff = 0;

    initial begin
        void'($value$plusargs("BACKPRESSURE=%d", backpressure));
        void'($value$plusargs("FRAMES=%d", frames));
        $readmemh(GOLD_FILE, gold);
        if ($isunknown(gold[N_PIX*CH-1])) $display("ERROR: %s tidak lengkap/tidak ada", GOLD_FILE);
        beats = 0;
        mis   = 0;
    end

    always @(posedge clk) begin
        if (!rst_n) ready <= 0;
        else        ready <= ($urandom_range(99) >= backpressure);
    end

    always @(posedge clk) begin
        if (rst_n && valid && ready) begin
            automatic int pix = beats % N_PIX;
            if (beats >= frames * N_PIX) begin
                $display("ERROR [%s]: beat berlebih", NAME);
                mis++;
            end else begin
                for (int c = 0; c < CH; c++) begin
                    automatic logic signed [7:0] got  = data[c*8 +: 8];
                    automatic logic signed [7:0] want = gold[pix*CH + c];
                    if (got !== want) begin
                        automatic int d = (got > want) ? got - want : want - got;
                        if (d > maxdiff) maxdiff = d;
                        if (mis < 10)
                            $display("  MISMATCH [%s] frame=%0d y=%0d x=%0d ch=%0d : RTL=%0d GOLD=%0d",
                                     NAME, beats / N_PIX, pix / OUT_W, pix % OUT_W, c, got, want);
                        mis++;
                    end
                end
            end
            beats++;
        end
    end

    always @(posedge report)
        $display("  [%s] beat diterima %0d / %0d, mismatch %0d, selisih maks %0d LSB",
                 NAME, beats, frames * N_PIX, mis, maxdiff);
endmodule

// --------------------------------------------------------------------------
module tb_int8;
    `include "tb_cfg_int8.svh"

    localparam int N_IN_PIX  = TB8_IN_W * TB8_IN_H;
    localparam int N_OUT_PIX = TB8_OUT_W * TB8_OUT_H;
    localparam int N_O2_PIX  = TB8_O2_W * TB8_O2_H;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic [TB8_IN_CH*8-1:0]  in_data;  logic in_valid, in_ready;
    logic [TB8_OUT_CH*8-1:0] out_data; logic out_valid, out_ready;
    logic [TB8_O2_CH*8-1:0]  o2_data;  logic o2_valid, o2_ready;
    int   o1_beats, o1_mis, o2_beats, o2_mis;
    logic report = 0;

    i8_sink #(.CH(TB8_OUT_CH), .N_PIX(N_OUT_PIX), .OUT_W(TB8_OUT_W),
              .GOLD_FILE("i8_gold.hex"), .NAME("out1")) u_snk1 (
        .clk, .rst_n, .data(out_data), .valid(out_valid), .ready(out_ready),
        .report, .beats(o1_beats), .mis(o1_mis));

    generate
        if (TB8_MODE == 0) begin : g_conv
            conv_kxk_int8 #(
                .IMAGE_WIDTH(TB8_IN_W), .IMAGE_HEIGHT(TB8_IN_H),
                .IN_CHANNELS(TB8_IN_CH), .OUT_CHANNELS(TB8_OUT_CH),
                .KERNEL(TB8_K), .STRIDE(TB8_S), .PAR_IC(TB8_PIC), .PAR_OC(TB8_POC)
            ) dut (
                .clk, .rst_n,
                .pixel_in(in_data), .valid_in(in_valid), .ready_in(in_ready),
                .pixel_out(out_data), .valid_out(out_valid), .ready_out(out_ready));
            initial begin o2_beats = 0; o2_mis = 0; end
        end else if (TB8_MODE == 1) begin : g_c3k2
            c3k2_int8 #(
                .IMAGE_WIDTH(TB8_IN_W), .IMAGE_HEIGHT(TB8_IN_H),
                .C1(TB8_IN_CH), .C2(TB8_OUT_CH), .C(TB8_C), .CB(TB8_CB),
                .P_CV1_IC(TB8_P1I),  .P_CV1_OC(TB8_P1O),
                .P_M1_IC(TB8_PM1I),  .P_M1_OC(TB8_PM1O),
                .P_M2_IC(TB8_PM2I),  .P_M2_OC(TB8_PM2O),
                .P_CV2_IC(TB8_P2I),  .P_CV2_OC(TB8_P2O),
                .PREFIX(TB8_PREFIX)
            ) dut (
                .clk, .rst_n,
                .pixel_in(in_data), .valid_in(in_valid), .ready_in(in_ready),
                .pixel_out(out_data), .valid_out(out_valid), .ready_out(out_ready));
            initial begin o2_beats = 0; o2_mis = 0; end
        end else begin : g_chain
            backbone_l0_l5_int8 #(.IMG(TB8_IN_W)) dut (
                .clk, .rst_n,
                .pixel_in(in_data), .valid_in(in_valid), .ready_in(in_ready),
                .p3_data(out_data), .p3_valid(out_valid), .p3_ready(out_ready),
                .l5_data(o2_data),  .l5_valid(o2_valid),  .l5_ready(o2_ready));
            i8_sink #(.CH(TB8_O2_CH), .N_PIX(N_O2_PIX), .OUT_W(TB8_O2_W),
                      .GOLD_FILE("i8_gold2.hex"), .NAME("out2")) u_snk2 (
                .clk, .rst_n, .data(o2_data), .valid(o2_valid), .ready(o2_ready),
                .report, .beats(o2_beats), .mis(o2_mis));
        end
    endgenerate

    int bubble = 0, frames = 1;
    longint cycles = 0;
    always @(posedge clk) if (rst_n) cycles++;

    // ---------------- sumber ----------------
    logic [7:0] in_mem [0:N_IN_PIX*TB8_IN_CH-1];
    initial begin
        void'($value$plusargs("BUBBLE=%d", bubble));
        void'($value$plusargs("FRAMES=%d", frames));
        $readmemh("i8_input.hex", in_mem);

        in_valid = 0; in_data = '0;
        repeat (30) @(posedge clk);   // > 100 ns: tunggu GSR selesai (simulasi netlist)
        rst_n = 1;
        @(posedge clk);

        for (int f = 0; f < frames; f++) begin
            for (int p = 0; p < N_IN_PIX; p++) begin
                while ($urandom_range(99) < bubble) begin
                    in_valid <= 0;
                    @(posedge clk);
                end
                for (int c = 0; c < TB8_IN_CH; c++) in_data[c*8 +: 8] <= in_mem[p*TB8_IN_CH + c];
                in_valid <= 1;
                @(posedge clk);
                while (!in_ready) @(posedge clk);
            end
        end
        in_valid <= 0;
    end

    // ---------------- penutup ----------------
    function automatic bit all_done();
        return o1_beats >= frames * N_OUT_PIX &&
               (TB8_MODE != 2 || o2_beats >= frames * N_O2_PIX);
    endfunction

    initial begin
        longint idle, last;
        bit ok;
        idle = 0;
        last = -1;
        wait (rst_n);
        // berhenti bila selesai, atau tidak ada keluaran baru selama 2 juta siklus
        while (!all_done() && idle < 2_000_000) begin
            @(posedge clk);
            if (o1_beats + o2_beats != last) begin
                last = o1_beats + o2_beats;
                idle = 0;
            end else idle++;
        end
        repeat (10) @(posedge clk);
        $display("==================================================");
        $display(" tb_int8 mode %0s: in %0dx%0dx%0d, out1 %0dx%0dx%0d, %0d frame",
                 TB8_MODE == 0 ? "conv" : TB8_MODE == 1 ? "c3k2" : "backbone L0-L5",
                 TB8_IN_W, TB8_IN_H, TB8_IN_CH, TB8_OUT_W, TB8_OUT_H, TB8_OUT_CH, frames);
        if (TB8_MODE == 2) $display("  out2 %0dx%0dx%0d", TB8_O2_W, TB8_O2_H, TB8_O2_CH);
        $display("  BUBBLE=%0d%%", bubble);
        if (idle >= 2_000_000) $display("ERROR: WATCHDOG - tidak ada keluaran selama 2 juta siklus");
        report = 1;
        #1;
        ok = all_done() && o1_beats == frames * N_OUT_PIX && o1_mis == 0;
        if (TB8_MODE == 2) ok = ok && o2_beats == frames * N_O2_PIX && o2_mis == 0;
        $display("  Siklus clock : %0d", cycles);
        $display("  STATUS: %s", ok ? "LULUS (bit-exact)" : "GAGAL");
        $display("==================================================");
        $stop;
    end
endmodule
