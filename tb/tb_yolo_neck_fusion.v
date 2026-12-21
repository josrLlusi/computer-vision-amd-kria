`timescale 1ns / 1ps

module tb_yolo_neck_fusion();

    localparam DATA_WIDTH = 16;
    localparam P3 = 128, P4 = 128, P5 = 256;
    localparam W = 8; // P3 8x8, P4 4x4, P5 2x2

    // ==========================================
    // 1. Sinyal Simulasi Testbench
    // ==========================================
    reg clk;
    reg rst_n;

    // Input Sinyal dari Backbone (Upstream)
    reg [(P3*DATA_WIDTH)-1:0]  p3_data_in;
    reg                         p3_valid_in;
    wire                        p3_ready_out;

    reg [(P4*DATA_WIDTH)-1:0]  p4_data_in;
    reg                         p4_valid_in;
    wire                        p4_ready_out;

    reg [(P5*DATA_WIDTH)-1:0] p5_data_in;
    reg                         p5_valid_in;
    wire                        p5_ready_out;

    // Ready Signal dari Detect Head (Downstream)
    reg head_small_ready;
    reg head_medium_ready;
    reg head_large_ready;

    // Output Sinyal menuju Detect Head
    wire [(P3*DATA_WIDTH)-1:0]  head_small_data;
    wire                         head_small_valid;

    wire [(P4*DATA_WIDTH)-1:0]  head_medium_data;
    wire                         head_medium_valid;

    wire [(P5*DATA_WIDTH)-1:0] head_large_data;
    wire                         head_large_valid;

    // ==========================================
    // 2. Instansiasi DUT (Device Under Test)
    // ==========================================
    yolo_neck_fusion #(
        .DATA_WIDTH(DATA_WIDTH),
        .P3_CH(P3), .P4_CH(P4), .P5_CH(P5),
        .IMG_WIDTH(W), .IMG_HEIGHT(W)
    ) u_dut (
        .clk(clk),
        .rst_n(rst_n),

        .p3_data_in(p3_data_in),
        .p3_valid_in(p3_valid_in),
        .p3_ready_out(p3_ready_out),

        .p4_data_in(p4_data_in),
        .p4_valid_in(p4_valid_in),
        .p4_ready_out(p4_ready_out),

        .p5_data_in(p5_data_in),
        .p5_valid_in(p5_valid_in),
        .p5_ready_out(p5_ready_out),

        .head_small_data(head_small_data),
        .head_small_valid(head_small_valid),
        .head_small_ready(head_small_ready),

        .head_medium_data(head_medium_data),
        .head_medium_valid(head_medium_valid),
        .head_medium_ready(head_medium_ready),

        .head_large_data(head_large_data),
        .head_large_valid(head_large_valid),
        .head_large_ready(head_large_ready)
    );

    // ==========================================
    // 3. Generator Clock (100 MHz -> Periode 10ns)
    // ==========================================
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // ==========================================
    // 4. Satu beat per piksel. Tahan data sampai diterima pada posedge.
    integer i3, i4, i5, ns, nm, nl, cycle, stall;
    reg [P3*DATA_WIDTH-1:0] small_ref [0:W*W-1];
    reg [P4*DATA_WIDTH-1:0] medium_ref [0:W*W/4-1];
    reg [P5*DATA_WIDTH-1:0] large_ref [0:W*W/16-1];

    // Ulangi frame yang sama untuk menguji urutan dan data saat backpressure.
    // Referensi berasal dari DUT tanpa stall, bukan golden model numerik.
    initial begin
        for (stall = 0; stall <= 1; stall = stall + 1) begin
            rst_n = 0;
            p3_valid_in = 0; p4_valid_in = 0; p5_valid_in = 0;
            p3_data_in = 0; p4_data_in = 0; p5_data_in = 0;
            head_small_ready = 1; head_medium_ready = 1; head_large_ready = 1;
            i3 = 0; i4 = 0; i5 = 0;
            ns = 0; nm = 0; nl = 0;
            repeat (3) @(negedge clk);
            rst_n = 1;
            for (cycle = 0; cycle < 400; cycle = cycle + 1) begin
                p3_valid_in = i3 < W*W;
                p4_valid_in = i4 < W*W/4;
                p5_valid_in = i5 < W*W/16;
                p3_data_in = {P3{16'h00a5 + i3[15:0]}};
                p4_data_in = {P4{16'h005a + i4[15:0]}};
                p5_data_in = {P5{16'h00ff + i5[15:0]}};
                head_small_ready  = !stall || cycle % 5 >= 2;
                head_medium_ready = !stall || cycle % 7 >= 3;
                head_large_ready  = !stall || cycle % 9 >= 4;
                @(posedge clk);
                if (p3_valid_in && p3_ready_out) i3 = i3 + 1;
                if (p4_valid_in && p4_ready_out) i4 = i4 + 1;
                if (p5_valid_in && p5_ready_out) i5 = i5 + 1;
                if (head_small_valid && head_small_ready) begin
                    if (ns >= W*W || ^head_small_data === 1'bx ||
                        (stall && head_small_data !== small_ref[ns]))
                        $fatal(1, "Small tidak cocok pada indeks %0d", ns);
                    small_ref[ns] = head_small_data;
                    ns = ns + 1;
                end
                if (head_medium_valid && head_medium_ready) begin
                    if (nm >= W*W/4 || ^head_medium_data === 1'bx ||
                        (stall && head_medium_data !== medium_ref[nm]))
                        $fatal(1, "Medium tidak cocok pada indeks %0d", nm);
                    medium_ref[nm] = head_medium_data;
                    nm = nm + 1;
                end
                if (head_large_valid && head_large_ready) begin
                    if (nl >= W*W/16 || ^head_large_data === 1'bx ||
                        (stall && head_large_data !== large_ref[nl]))
                        $fatal(1, "Large tidak cocok pada indeks %0d", nl);
                    large_ref[nl] = head_large_data;
                    nl = nl + 1;
                end
                @(negedge clk);
            end
            $display("stall=%0d input=%0d/%0d/%0d output=%0d/%0d/%0d",
                     stall, i3, i4, i5, ns, nm, nl);
            if (i3 != W*W || i4 != W*W/4 || i5 != W*W/16 ||
                ns != i3 || nm != i4 || nl != i5)
                $fatal(1, "Jumlah transaksi Neck tidak sesuai");
        end
        $display("PASS aliran data Neck");
        $finish;
    end
endmodule
