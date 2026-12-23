// ============================================================================
// tb_t2_mesin - uji sistem rtl/tahap2/t2_mesin.sv: program L6-22 penuh dari DDR (model AXI dengan
// ready/valid acak), lalu image masukan head di DDR dibandingkan dengan golden prog_neck.
// Data dari: python kria/e2e/buat_program_neck.py --out <folder>
//   +DIR=<folder>   +PR=<persen siklus siap/valid di model DDR, bawaan 75>
// ============================================================================
`timescale 1ns / 1ps

module tb_t2_mesin;
    localparam int RD_LAT = 3;
    localparam int DDRW = 1 << 21;                      // word 32 bit (8 MB)
    localparam logic [31:0] A_IMG = 32'h0010_0000, A_L4 = 32'h0040_0000, A_L5 = 32'h0050_0000,
                            A_HEAD = 32'h0060_0000;
    localparam int NHEAD = 11200;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    // AXI-Lite
    logic [5:0]  s_awaddr = 0, s_araddr = 0;
    logic        s_awvalid = 0, s_wvalid = 0, s_arvalid = 0;
    logic [31:0] s_wdata = 0;
    logic        s_awready, s_wready, s_bvalid, s_arready, s_rvalid;
    logic [1:0]  s_bresp, s_rresp;
    logic [31:0] s_rdata;
    // AXI4
    logic [39:0] araddr, awaddr;
    logic [7:0]  arlen, awlen;
    logic [2:0]  arsize, awsize, arprot, awprot;
    logic [1:0]  arburst, awburst;
    logic [3:0]  arcache, awcache;
    logic        arvalid, awvalid, wvalid, wlast, rready, bready;
    logic        arready = 0, awready = 0, wready = 0, rvalid = 0, rlast = 0, bvalid = 0;
    logic [127:0] rdata = 0, wdata;
    logic [15:0] wstrb;
    logic        irq;

    t2_mesin #(.RD_LAT(RD_LAT)) dut (
        .clk, .rst_n,
        .s_axil_awaddr(s_awaddr), .s_axil_awvalid(s_awvalid), .s_axil_awready(s_awready),
        .s_axil_wdata(s_wdata), .s_axil_wstrb(4'hF), .s_axil_wvalid(s_wvalid), .s_axil_wready(s_wready),
        .s_axil_bresp(s_bresp), .s_axil_bvalid(s_bvalid), .s_axil_bready(1'b1),
        .s_axil_araddr(s_araddr), .s_axil_arvalid(s_arvalid), .s_axil_arready(s_arready),
        .s_axil_rdata(s_rdata), .s_axil_rresp(s_rresp), .s_axil_rvalid(s_rvalid), .s_axil_rready(1'b1),
        .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst),
        .m_axi_arcache(arcache), .m_axi_arprot(arprot), .m_axi_arvalid(arvalid), .m_axi_arready(arready),
        .m_axi_rdata(rdata), .m_axi_rresp(2'b00), .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready),
        .m_axi_awaddr(awaddr), .m_axi_awlen(awlen), .m_axi_awsize(awsize), .m_axi_awburst(awburst),
        .m_axi_awcache(awcache), .m_axi_awprot(awprot), .m_axi_awvalid(awvalid), .m_axi_awready(awready),
        .m_axi_wdata(wdata), .m_axi_wstrb(wstrb), .m_axi_wlast(wlast), .m_axi_wvalid(wvalid), .m_axi_wready(wready),
        .m_axi_bresp(2'b00), .m_axi_bvalid(bvalid), .m_axi_bready(bready), .irq);

    // ------------------------------------------------------------------ model DDR (word 32 bit)
    logic [31:0] ddr [0:DDRW-1];
    int pr;
    typedef struct { longint a; int len; } burst_t;
    burst_t arq[$], awq[$];
    int rbeat = 0, wbeat = 0, bcnt = 0, galat = 0, n_ar = 0, n_aw = 0;

    function automatic bit cek_burst(longint a, int len);
        // INCR 16 byte, tidak melewati 4 KB, maksimal 16 beat
        return ((a % 16) == 0) && (len < 16) && ((a % 4096) + (len + 1) * 16 <= 4096);
    endfunction

    always @(posedge clk) begin
        if (rst_n) begin
            longint a;
            // AR
            if (arvalid && arready) begin
                if (!cek_burst(araddr, arlen) || arsize != 4 || arburst != 1) begin
                    galat++; $display("GALAT AR %h len %0d", araddr, arlen);
                end
                arq.push_back('{araddr, arlen}); n_ar++;
            end
            arready <= ($urandom % 100) < pr;
            // R
            if (rvalid && rready) begin
                if (rlast) begin void'(arq.pop_front()); rbeat = 0; end
                else rbeat++;
            end
            if (!rvalid || rready) begin
                if (arq.size() > 0 && ($urandom % 100) < pr) begin
                    a = (arq[0].a + rbeat * 16) / 4;
                    rdata  <= {ddr[a+3], ddr[a+2], ddr[a+1], ddr[a]};
                    rlast  <= (rbeat == arq[0].len);
                    rvalid <= 1'b1;
                end else rvalid <= 1'b0;
            end
            // AW / W / B
            if (awvalid && awready) begin
                if (!cek_burst(awaddr, awlen) || awsize != 4 || awburst != 1) begin
                    galat++; $display("GALAT AW %h len %0d", awaddr, awlen);
                end
                awq.push_back('{awaddr, awlen}); n_aw++;
            end
            awready <= ($urandom % 100) < pr;
            if (wvalid && wready) begin
                a = (awq[0].a + wbeat * 16) / 4;
                if (wstrb != 16'hFFFF) begin galat++; $display("GALAT WSTRB"); end
                {ddr[a+3], ddr[a+2], ddr[a+1], ddr[a]} = wdata;
                if (wlast != (wbeat == awq[0].len)) begin galat++; $display("GALAT WLAST beat %0d len %0d", wbeat, awq[0].len); end
                if (wbeat == awq[0].len) begin void'(awq.pop_front()); wbeat = 0; bcnt++; end
                else wbeat++;
            end
            wready <= (awq.size() > 0) && (($urandom % 100) < pr);
            if (bvalid && bready) bcnt--;
            bvalid <= (bcnt > 0) && (($urandom % 100) < pr);
        end
    end

    // ------------------------------------------------------------------ AXI-Lite
    task automatic tulis(input logic [5:0] a, input logic [31:0] d);
        bit aw_ok = 0, w_ok = 0;
        s_awaddr <= a; s_wdata <= d; s_awvalid <= 1; s_wvalid <= 1;
        while (!(aw_ok && w_ok)) begin
            @(posedge clk);
            if (s_awvalid && s_awready) begin aw_ok = 1; s_awvalid <= 0; end
            if (s_wvalid && s_wready) begin w_ok = 1; s_wvalid <= 0; end
        end
        do @(posedge clk); while (!s_bvalid);
    endtask
    task automatic baca(input logic [5:0] a, output logic [31:0] d);
        s_araddr <= a; s_arvalid <= 1;
        do @(posedge clk); while (!s_arready);
        s_arvalid <= 0;
        do @(posedge clk); while (!s_rvalid);
        d = s_rdata;
    endtask

    // ------------------------------------------------------------------ utama
    logic [127:0] gold [0:NHEAD-1];
    initial begin
        string dir;
        logic [31:0] st, c_tot, c_conv, c_elt, c_attn, c_io, pcv;
        int mis;
        if (!$value$plusargs("DIR=%s", dir)) dir = ".";
        if (!$value$plusargs("PR=%d", pr)) pr = 75;
        $readmemh({dir, "/neck_img.hex"}, ddr, A_IMG / 4);
        $readmemh({dir, "/ddr_l4.hex"}, ddr, A_L4 / 4);
        $readmemh({dir, "/ddr_l5.hex"}, ddr, A_L5 / 4);
        $readmemh({dir, "/head_in_gold.hex"}, gold);
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);
        tulis(6'h08, A_IMG);  tulis(6'h0C, 0);
        tulis(6'h10, A_L4);   tulis(6'h14, 0);
        tulis(6'h18, A_L5);   tulis(6'h1C, 0);
        tulis(6'h20, A_HEAD); tulis(6'h24, 0);
        tulis(6'h00, 1);
        do begin
            repeat (2000) @(posedge clk);
            baca(6'h04, st);
        end while (!st[1]);
        baca(6'h28, c_tot); baca(6'h2C, c_conv); baca(6'h30, c_elt); baca(6'h34, c_attn);
        baca(6'h38, c_io); baca(6'h3C, pcv);
        mis = 0;
        for (int i = 0; i < NHEAD; i++) begin
            int a;
            logic [127:0] v;
            a = A_HEAD / 4 + 4 * i;
            v = {ddr[a+3], ddr[a+2], ddr[a+1], ddr[a]};
            if (v !== gold[i]) begin
                if (mis < 5) $display("  beda word %0d: rtl %h gold %h", i, v, gold[i]);
                mis++;
            end
        end
        $display("status %b, PC akhir %0d, burst baca %0d, burst tulis %0d, galat protokol %0d", st[2:0], pcv, n_ar, n_aw, galat);
        $display("siklus: total %0d = CONV %0d + ADD/MAXPOOL5 %0d + ATTN %0d + lain %0d  (%.2f ms @ 100 MHz)",
                 c_tot, c_conv, c_elt, c_attn, c_io, c_tot / 1.0e5);
        $display("image head: %0d/%0d word sama dengan golden (PR %0d%%)", NHEAD - mis, NHEAD, pr);
        $display("STATUS: %s", (mis == 0 && galat == 0 && st[2] == 0) ? "LULUS" : "GAGAL");
        $finish;
    end

    initial begin
        #200000000;     // 20 juta siklus
        $display("TIMEOUT"); $display("STATUS: GAGAL"); $finish;
    end
endmodule
