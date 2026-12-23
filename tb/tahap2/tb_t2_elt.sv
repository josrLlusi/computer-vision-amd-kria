// ============================================================================
// tb_t2_elt - uji bit-exact rtl/tahap2/t2_elt.sv (ADD, MAXPOOL5) terhadap golden prog_neck (data dari
// kria/e2e/siapkan_uji_rtl_t2.py --jenis ADD MAXPOOL5). Semua folder di +DAFTAR dijalankan berurutan.
//   +DAFTAR=<out>/daftar.txt
// ============================================================================
`timescale 1ns / 1ps

module tb_t2_elt;
    localparam int AW = 15, RD_LAT = 2, MAXO = 32768;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic         start, busy, done;
    logic [31:0]  inst [0:31];
    logic         rd_en, wr_en;
    logic [AW-1:0] rd_addr, wr_addr;
    logic [127:0] rd_data, wr_data;
    logic [31:0]  n_siklus;

    t2_elt #(.AW(AW), .RD_LAT(RD_LAT)) dut (
        .clk, .rst_n, .start, .inst, .busy, .done,
        .rd_en, .rd_addr, .rd_data, .wr_en, .wr_addr, .wr_data, .n_siklus);

    // memori aktivasi, baca berlatensi RD_LAT (=2); baca tanpa rd_en memberi X (cek alamat pad tidak dibaca)
    logic [127:0] mem [0:(1<<AW)-1];
    logic [127:0] rd1;
    always @(posedge clk) begin
        rd1     <= rd_en ? mem[rd_addr] : 'x;
        rd_data <= rd1;
        if (wr_en) mem[wr_addr] <= wr_data;
    end

    logic [127:0] gold [0:MAXO-1];

    initial begin
        string daftar, dir, line;
        int fd, fi, base, nw, nb, mis, total_pass, total;
        longint siklus_total;
        if (!$value$plusargs("DAFTAR=%s", daftar)) daftar = "daftar.txt";
        start = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        fd = $fopen(daftar, "r");
        if (fd == 0) begin $display("GAGAL buka %s", daftar); $finish; end
        total = 0; total_pass = 0; siklus_total = 0;
        while (!$feof(fd)) begin
            if ($fgets(line, fd) == 0) break;
            if (line.len() < 2) continue;
            dir = line.substr(0, line.len() - 2);
            if (dir[dir.len()-1] == "\r") dir = dir.substr(0, dir.len() - 2);
            $readmemh({dir, "/inst.hex"}, inst);
            $readmemh({dir, "/act.hex"}, mem);
            fi = $fopen({dir, "/info.txt"}, "r");
            void'($fscanf(fi, "%d %d %d", base, nw, nb));
            $fclose(fi);
            $readmemh({dir, "/gold.hex"}, gold);
            @(posedge clk);
            start = 1; @(posedge clk); start = 0;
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
            siklus_total += n_siklus;
            $display("%s %-40s op %0d, %0d/%0d word sama, %0d siklus",
                     (mis == 0) ? "LULUS" : "GAGAL", dir, inst[0][3:0], nw - mis, nw, n_siklus);
        end
        $fclose(fd);
        $display("==== RINGKASAN: %0d/%0d instruksi lulus, total %0d siklus", total_pass, total, siklus_total);
        $display("STATUS: %s", (total_pass == total) ? "LULUS" : "GAGAL");
        $finish;
    end

    initial begin
        #2000000000;
        $display("TIMEOUT"); $finish;
    end
endmodule
