// ============================================================================
// tb_t2_conv - uji bit-exact rtl/tahap2/t2_conv.sv terhadap golden prog_neck (data dari
// kria/e2e/siapkan_uji_rtl_t2.py). Semua folder di +DAFTAR dijalankan berurutan.
//   +DAFTAR=<out>/daftar.txt   +GAP=<persen siklus tanpa beat blob>
// ============================================================================
`timescale 1ns / 1ps

module tb_t2_conv;
    localparam int AW = 15, RD_LAT = 2, MAXB = 40000, MAXO = 32768;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic         start, busy, done;
    logic [31:0]  inst [0:31];
    logic         rd_en, wr_en;
    logic [AW-1:0] rd_addr, wr_addr;
    logic [127:0] rd_data, wr_data;
    logic [127:0] s_data;
    logic         s_valid, s_ready;
    logic [31:0]  n_siklus;

    t2_conv #(.AW(AW), .RD_LAT(RD_LAT)) dut (
        .clk, .rst_n, .start, .inst, .busy, .done,
        .rd_en, .rd_addr, .rd_data, .wr_en, .wr_addr, .wr_data,
        .s_data, .s_valid, .s_ready, .n_siklus);

    // memori aktivasi, baca berlatensi RD_LAT (=2)
    logic [127:0] mem [0:(1<<AW)-1];
    logic [127:0] rd1;
    always @(posedge clk) begin
        rd1     <= mem[rd_addr];
        rd_data <= rd1;
        if (wr_en) mem[wr_addr] <= wr_data;
    end

    // blob
    logic [127:0] blob [0:MAXB-1];
    logic [127:0] gold [0:MAXO-1];
    int nbeat, bi, gap;
    always @(posedge clk) begin
        if (s_valid && s_ready) bi <= bi + 1;
    end
    always_comb begin
        s_data = blob[bi];
    end
    always @(posedge clk) begin
        s_valid <= (bi < nbeat) && (($urandom % 100) >= gap);
        if (s_valid && s_ready && bi + 1 >= nbeat) s_valid <= 1'b0;
    end

    initial begin
        string daftar, dir, line;
        int fd, fi, base, nw, nb, mis, total_pass, total, t0;
        if (!$value$plusargs("DAFTAR=%s", daftar)) daftar = "daftar.txt";
        if (!$value$plusargs("GAP=%d", gap)) gap = 20;
        start = 0; nbeat = 0; bi = 0; s_valid = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        fd = $fopen(daftar, "r");
        if (fd == 0) begin $display("GAGAL buka %s", daftar); $finish; end
        total = 0; total_pass = 0;
        while (!$feof(fd)) begin
            if ($fgets(line, fd) == 0) break;
            if (line.len() < 2) continue;
            dir = line.substr(0, line.len() - 2);      // buang '\n'
            if (dir[dir.len()-1] == "\r") dir = dir.substr(0, dir.len() - 2);
            $readmemh({dir, "/inst.hex"}, inst);
            $readmemh({dir, "/act.hex"}, mem);
            fi = $fopen({dir, "/info.txt"}, "r");
            void'($fscanf(fi, "%d %d %d", base, nw, nb));
            $fclose(fi);
            if (nb > 0) $readmemh({dir, "/blob.hex"}, blob);
            $readmemh({dir, "/gold.hex"}, gold);
            @(posedge clk);
            nbeat = nb; bi = 0;
            start = 1; @(posedge clk); start = 0;
            t0 = $time;
            wait (done);
            @(posedge clk);
            mis = 0;
            for (int i = 0; i < nw; i++)
                if (mem[base + i] !== gold[i]) begin
                    if (mis < 3) $display("  beda @%0d: rtl %h gold %h", base + i, mem[base + i], gold[i]);
                    mis++;
                end
            total++;
            if (mis == 0) total_pass++;
            $display("%s %-40s %0d/%0d word sama, %0d siklus, blob %0d beat",
                     (mis == 0) ? "LULUS" : "GAGAL", dir, nw - mis, nw, n_siklus, nb);
            nbeat = 0;
        end
        $fclose(fd);
        $display("==== RINGKASAN: %0d/%0d instruksi lulus (GAP %0d%%)", total_pass, total, gap);
        $display("STATUS: %s", (total_pass == total) ? "LULUS" : "GAGAL");
        $finish;
    end

    initial begin
        #2000000000;
        $display("TIMEOUT"); $finish;
    end
endmodule
