// ============================================================================
// t2_mesin - mesin INT8 terprogram tahap 2 (layer 6-22 YOLO26n): pengurut program + AXI + memori aktivasi
//
// Program (format scripts/int8/prog_neck.py) dibaca dari DDR mulai IMG_BASE, satu instruksi = 32 word
// (128 byte, 8 beat). Opcode: CONV -> t2_conv (blob bobot dialirkan dari DDR), ADD / MAXPOOL5 -> t2_elt,
// ATTN -> t2_attn, LOAD (DDR -> memori aktivasi), STORE (memori aktivasi -> DDR), END.
// Register pointer DDR: 0 = keluaran layer 4 (P3), 1 = keluaran layer 5, 2 = image masukan head.
//
// AXI-Lite (word 32 bit, offset byte):
//   0x00 W: bit0 = start.            R: status (sama dengan 0x04)
//   0x04 R: bit0 sibuk, bit1 selesai (lengket, dihapus saat start), bit2 galat AXI (RRESP/BRESP != OKAY)
//   0x08/0x0C IMG_BASE lo/hi   0x10/0x14 REG0 lo/hi   0x18/0x1C REG1 lo/hi   0x20/0x24 REG2 lo/hi
//   0x28 siklus total  0x2C siklus CONV  0x30 siklus ADD/MAXPOOL5  0x34 siklus ATTN  0x38 siklus lain
//   (ambil instruksi, LOAD, STORE)  0x3C PC terakhir
// AXI4 master 128 bit: burst INCR maksimal 16 beat, tidak melewati batas 4 KB. Alamat harus kelipatan 16 byte.
// Memori aktivasi: DEPTH word x 128 bit (URAM), baca berlatensi RD_LAT.
// ============================================================================
`timescale 1ns / 1ps

module t2_mem #(
    parameter int AW = 15, DEPTH = 24576, RD_LAT = 3
)(
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [127:0]  wdata,
    input  logic [AW-1:0] raddr,
    output logic [127:0]  rdata
);
    (* ram_style = "ultra" *) logic [127:0] m [0:DEPTH-1];
    logic [127:0] p [1:RD_LAT];
    always_ff @(posedge clk) begin
        if (we) m[waddr] <= wdata;
        p[1] <= m[raddr];
        for (int k = 2; k <= RD_LAT; k++) p[k] <= p[k-1];
    end
    assign rdata = p[RD_LAT];
endmodule


module t2_mesin #(
    parameter int AW     = 15,
    parameter int DEPTH  = 24576,
    parameter int RD_LAT = 3,
    parameter int A_W    = 40,
    parameter int MAXOUT = 8          // burst baca yang boleh tertunda
)(
    input  logic          clk,
    input  logic          rst_n,
    // AXI-Lite slave
    input  logic [5:0]    s_axil_awaddr,
    input  logic          s_axil_awvalid,
    output logic          s_axil_awready,
    input  logic [31:0]   s_axil_wdata,
    input  logic [3:0]    s_axil_wstrb,
    input  logic          s_axil_wvalid,
    output logic          s_axil_wready,
    output logic [1:0]    s_axil_bresp,
    output logic          s_axil_bvalid,
    input  logic          s_axil_bready,
    input  logic [5:0]    s_axil_araddr,
    input  logic          s_axil_arvalid,
    output logic          s_axil_arready,
    output logic [31:0]   s_axil_rdata,
    output logic [1:0]    s_axil_rresp,
    output logic          s_axil_rvalid,
    input  logic          s_axil_rready,
    // AXI4 master
    output logic [A_W-1:0] m_axi_araddr,
    output logic [7:0]    m_axi_arlen,
    output logic [2:0]    m_axi_arsize,
    output logic [1:0]    m_axi_arburst,
    output logic [3:0]    m_axi_arcache,
    output logic [2:0]    m_axi_arprot,
    output logic          m_axi_arvalid,
    input  logic          m_axi_arready,
    input  logic [127:0]  m_axi_rdata,
    input  logic [1:0]    m_axi_rresp,
    input  logic          m_axi_rlast,
    input  logic          m_axi_rvalid,
    output logic          m_axi_rready,
    output logic [A_W-1:0] m_axi_awaddr,
    output logic [7:0]    m_axi_awlen,
    output logic [2:0]    m_axi_awsize,
    output logic [1:0]    m_axi_awburst,
    output logic [3:0]    m_axi_awcache,
    output logic [2:0]    m_axi_awprot,
    output logic          m_axi_awvalid,
    input  logic          m_axi_awready,
    output logic [127:0]  m_axi_wdata,
    output logic [15:0]   m_axi_wstrb,
    output logic          m_axi_wlast,
    output logic          m_axi_wvalid,
    input  logic          m_axi_wready,
    input  logic [1:0]    m_axi_bresp,
    input  logic          m_axi_bvalid,
    output logic          m_axi_bready,
    output logic          irq
);
    localparam logic [3:0] OP_CONV = 4'd1, OP_ADD = 4'd2, OP_MP = 4'd3, OP_ATTN = 4'd4,
                           OP_LOAD = 4'd5, OP_STORE = 4'd6, OP_END = 4'd15;

    assign m_axi_arsize = 3'd4;  assign m_axi_arburst = 2'b01; assign m_axi_arcache = 4'b0011; assign m_axi_arprot = 3'b000;
    assign m_axi_awsize = 3'd4;  assign m_axi_awburst = 2'b01; assign m_axi_awcache = 4'b0011; assign m_axi_awprot = 3'b000;
    assign m_axi_wstrb  = 16'hFFFF;
    assign m_axi_bready = 1'b1;

    // ================================================================== AXI-Lite
    logic [31:0] r_img [0:1], r_reg [0:5];
    logic        start_p, st_busy, st_done, st_err;
    logic [31:0] cyc_tot, cyc_conv, cyc_elt, cyc_attn, cyc_io, pc;
    logic        aw_ok, w_ok;
    logic [5:0]  aw_a;
    logic [31:0] w_d;
    assign s_axil_awready = !aw_ok;
    assign s_axil_wready  = !w_ok;
    assign s_axil_bresp   = 2'b00;
    assign s_axil_rresp   = 2'b00;
    assign s_axil_arready = !s_axil_rvalid;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_ok <= 0; w_ok <= 0; aw_a <= 0; w_d <= 0; s_axil_bvalid <= 0; s_axil_rvalid <= 0; s_axil_rdata <= 0;
            start_p <= 0;
            for (int k = 0; k < 2; k++) r_img[k] <= 0;
            for (int k = 0; k < 6; k++) r_reg[k] <= 0;
        end else begin
            start_p <= 1'b0;
            if (s_axil_awvalid && !aw_ok) begin aw_ok <= 1'b1; aw_a <= s_axil_awaddr; end
            if (s_axil_wvalid && !w_ok)   begin w_ok <= 1'b1; w_d <= s_axil_wdata; end
            if (aw_ok && w_ok && !s_axil_bvalid) begin
                case (aw_a[5:2])
                    4'd0: start_p <= w_d[0];
                    4'd2: r_img[0] <= w_d;
                    4'd3: r_img[1] <= w_d;
                    4'd4, 4'd5, 4'd6, 4'd7, 4'd8, 4'd9: r_reg[aw_a[5:2] - 4] <= w_d;
                    default: ;
                endcase
                s_axil_bvalid <= 1'b1; aw_ok <= 1'b0; w_ok <= 1'b0;
            end
            if (s_axil_bvalid && s_axil_bready) s_axil_bvalid <= 1'b0;
            if (s_axil_arvalid && !s_axil_rvalid) begin
                s_axil_rvalid <= 1'b1;
                case (s_axil_araddr[5:2])
                    4'd0, 4'd1: s_axil_rdata <= {29'd0, st_err, st_done, st_busy};
                    4'd2: s_axil_rdata <= r_img[0];
                    4'd3: s_axil_rdata <= r_img[1];
                    4'd4, 4'd5, 4'd6, 4'd7, 4'd8, 4'd9: s_axil_rdata <= r_reg[s_axil_araddr[5:2] - 4];
                    4'd10: s_axil_rdata <= cyc_tot;
                    4'd11: s_axil_rdata <= cyc_conv;
                    4'd12: s_axil_rdata <= cyc_elt;
                    4'd13: s_axil_rdata <= cyc_attn;
                    4'd14: s_axil_rdata <= cyc_io;
                    default: s_axil_rdata <= pc;
                endcase
            end
            if (s_axil_rvalid && s_axil_rready) s_axil_rvalid <= 1'b0;
        end
    end
    assign irq = st_done;
    wire [63:0] img_base = {r_img[1], r_img[0]};

    // ================================================================== memori aktivasi
    logic          m_we;
    logic [AW-1:0] m_wa, m_ra;
    logic [127:0]  m_wd, m_rd;
    t2_mem #(.AW(AW), .DEPTH(DEPTH), .RD_LAT(RD_LAT)) u_mem (
        .clk, .we(m_we), .waddr(m_wa), .wdata(m_wd), .raddr(m_ra), .rdata(m_rd));

    // ================================================================== unit hitung
    logic [31:0] inst [0:31];
    logic        go_conv, go_elt, go_attn;
    logic        dn_conv, dn_elt, dn_attn, bz_conv, bz_elt, bz_attn;
    logic          c_re, e_re, a_re, c_we, e_we, a_we;
    logic [AW-1:0] c_ra, e_ra, a_ra, c_wa, e_wa, a_wa;
    logic [127:0]  c_wd, e_wd, a_wd;
    logic [127:0]  s_data;
    logic          s_valid, s_ready;
    logic [31:0]   ns_conv, ns_elt, ns_attn;

    t2_conv #(.AW(AW), .RD_LAT(RD_LAT)) u_conv (
        .clk, .rst_n, .start(go_conv), .inst, .busy(bz_conv), .done(dn_conv),
        .rd_en(c_re), .rd_addr(c_ra), .rd_data(m_rd), .wr_en(c_we), .wr_addr(c_wa), .wr_data(c_wd),
        .s_data, .s_valid, .s_ready, .n_siklus(ns_conv));
    t2_elt #(.AW(AW), .RD_LAT(RD_LAT)) u_elt (
        .clk, .rst_n, .start(go_elt), .inst, .busy(bz_elt), .done(dn_elt),
        .rd_en(e_re), .rd_addr(e_ra), .rd_data(m_rd), .wr_en(e_we), .wr_addr(e_wa), .wr_data(e_wd),
        .n_siklus(ns_elt));
    t2_attn #(.AW(AW), .RD_LAT(RD_LAT)) u_attn (
        .clk, .rst_n, .start(go_attn), .inst, .busy(bz_attn), .done(dn_attn),
        .rd_en(a_re), .rd_addr(a_ra), .rd_data(m_rd), .wr_en(a_we), .wr_addr(a_wa), .wr_data(a_wd),
        .n_siklus(ns_attn));

    // ================================================================== pembaca AXI (instruksi, blob, LOAD)
    localparam logic [1:0] D_INST = 2'd0, D_BLOB = 2'd1, D_LOAD = 2'd2;
    logic           rq_go;
    logic [A_W-1:0] rq_addr;
    logic [31:0]    rq_n;
    logic [1:0]     rq_dest;
    logic [A_W-1:0] ar_a;
    logic [31:0]    ar_left, r_left;
    logic [4:0]     outst;
    logic [1:0]     rdest;
    logic [3:0]     ib;              // beat instruksi
    logic [AW-1:0]  ld_a;            // alamat tulis LOAD

    function automatic logic [8:0] panjang(input logic [A_W-1:0] a, input logic [31:0] sisa);
        logic [8:0] b4k;
        logic [8:0] n;
        b4k = 9'((13'd4096 - {1'b0, a[11:0]}) >> 4);
        n = (sisa < 16) ? 9'(sisa) : 9'd16;
        return (b4k < n) ? b4k : n;
    endfunction

    wire r_fire = m_axi_rvalid && m_axi_rready;
    always_comb begin
        case (rdest)
            D_BLOB:  m_axi_rready = s_ready && (r_left != 0);
            default: m_axi_rready = (r_left != 0);
        endcase
    end
    assign s_data  = m_axi_rdata;
    assign s_valid = m_axi_rvalid && (rdest == D_BLOB) && (r_left != 0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axi_arvalid <= 0; m_axi_araddr <= 0; m_axi_arlen <= 0;
            ar_a <= 0; ar_left <= 0; r_left <= 0; outst <= 0; rdest <= 0; ib <= 0;
            for (int k = 0; k < 32; k++) inst[k] <= 0;
        end else begin
            logic inc, dec;
            inc = 1'b0; dec = 1'b0;
            if (rq_go) begin
                ar_a <= rq_addr; ar_left <= rq_n; r_left <= rq_n; rdest <= rq_dest; ib <= 0;
            end else begin
                if (m_axi_arvalid) begin
                    if (m_axi_arready) m_axi_arvalid <= 1'b0;
                end else if (ar_left != 0 && outst < MAXOUT) begin
                    logic [8:0] n;
                    n = panjang(ar_a, ar_left);
                    m_axi_araddr  <= ar_a;
                    m_axi_arlen   <= 8'(n - 1);
                    m_axi_arvalid <= 1'b1;
                    ar_a    <= ar_a + (A_W'(n) << 4);
                    ar_left <= ar_left - n;
                    inc = 1'b1;
                end
                if (r_fire) begin
                    r_left <= r_left - 1;
                    if (m_axi_rlast) dec = 1'b1;
                    if (rdest == D_INST) begin
                        for (int k = 0; k < 4; k++) inst[4*ib + k] <= m_axi_rdata[32*k +: 32];
                        ib <= ib + 1;
                    end
                end
            end
            outst <= outst + inc - dec;
        end
    end

    // ================================================================== penulis AXI (STORE)
    logic           st_go;
    logic [A_W-1:0] st_addr;
    logic [31:0]    st_n;
    logic [AW-1:0]  st_src;
    logic [A_W-1:0] aw_ad, w_ad;
    logic [31:0]    aw_left, w_left, f_left;
    logic [8:0]     wb_left;
    logic [AW-1:0]  f_a;
    logic [15:0]    nb_aw, nb_b;
    logic           f_v [1:RD_LAT];
    logic [127:0]   fifo [0:15];
    logic [3:0]     fw, fr;
    logic [4:0]     fcnt, finfl;
    logic           f_re;
    logic           st_aktif;
    assign f_re = st_aktif && (f_left != 0) && (fcnt + finfl < 5'd16);
    wire  w_fire = m_axi_wvalid && m_axi_wready;
    assign m_axi_wvalid = (fcnt != 0) && (wb_left != 0);
    assign m_axi_wdata  = fifo[fr];
    assign m_axi_wlast  = (wb_left == 1);
    always_ff @(posedge clk) if (f_v[RD_LAT]) fifo[fw] <= m_rd;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axi_awvalid <= 0; m_axi_awaddr <= 0; m_axi_awlen <= 0;
            aw_ad <= 0; w_ad <= 0; aw_left <= 0; w_left <= 0; f_left <= 0; wb_left <= 0; f_a <= 0;
            nb_aw <= 0; nb_b <= 0; fw <= 0; fr <= 0; fcnt <= 0; finfl <= 0; st_aktif <= 0;
            for (int k = 1; k <= RD_LAT; k++) f_v[k] <= 0;
        end else begin
            logic push, pop;
            push = f_v[RD_LAT];
            pop  = w_fire;
            f_v[1] <= f_re;
            for (int k = 2; k <= RD_LAT; k++) f_v[k] <= f_v[k-1];
            if (st_go) begin
                aw_ad <= st_addr; w_ad <= st_addr; aw_left <= st_n; w_left <= st_n; f_left <= st_n;
                f_a <= st_src; nb_aw <= 0; nb_b <= 0; wb_left <= 0; st_aktif <= 1'b1;
            end else begin
                // AW
                if (m_axi_awvalid) begin
                    if (m_axi_awready) m_axi_awvalid <= 1'b0;
                end else if (aw_left != 0) begin
                    logic [8:0] n;
                    n = panjang(aw_ad, aw_left);
                    m_axi_awaddr  <= aw_ad;
                    m_axi_awlen   <= 8'(n - 1);
                    m_axi_awvalid <= 1'b1;
                    aw_ad   <= aw_ad + (A_W'(n) << 4);
                    aw_left <= aw_left - n;
                    nb_aw   <= nb_aw + 1;
                end
                // baca memori aktivasi ke FIFO
                if (f_re) begin f_a <= f_a + 1; f_left <= f_left - 1; end
                // W
                if (wb_left == 0 && w_left != 0) begin
                    logic [8:0] n;
                    n = panjang(w_ad, w_left);
                    wb_left <= n;
                    w_ad    <= w_ad + (A_W'(n) << 4);
                    w_left  <= w_left - n;
                end else if (w_fire) wb_left <= wb_left - 1;
                if (m_axi_bvalid) nb_b <= nb_b + 1;
                if (st_aktif && aw_left == 0 && !m_axi_awvalid && w_left == 0 && wb_left == 0 &&
                    f_left == 0 && nb_b == nb_aw && !m_axi_bvalid) st_aktif <= 1'b0;
            end
            if (push) fw <= fw + 1;
            if (pop)  fr <= fr + 1;
            fcnt  <= fcnt + push - pop;
            finfl <= finfl + f_re - push;
        end
    end

    // ================================================================== pengurut
    typedef enum logic [2:0] {Q_IDLE, Q_FETCH, Q_WFETCH, Q_DEC, Q_WAIT, Q_NEXT} q_t;
    q_t q;
    logic [3:0] cur;
    logic [3:0] op;
    assign op = inst[0][3:0];
    logic [63:0] regp;
    always_comb begin
        case (inst[16][1:0])
            2'd0:    regp = {r_reg[1], r_reg[0]};
            2'd1:    regp = {r_reg[3], r_reg[2]};
            default: regp = {r_reg[5], r_reg[4]};
        endcase
    end
    wire [31:0] n_out = inst[3][31:16] * inst[3][15:0] * inst[2][7:0];   // word ref keluaran
    wire [31:0] n_in0 = inst[6][31:16] * inst[6][15:0] * inst[5][7:0];   // word ref masukan 0
    wire baca_kosong = (r_left == 0) && (outst == 0) && !rq_go;
    logic udone;                     // pulsa selesai unit, dilatch selama Q_WAIT
    logic unit_done;
    always_comb begin
        case (cur)
            OP_CONV:  unit_done = (udone || dn_conv) && baca_kosong;
            OP_ADD, OP_MP: unit_done = udone || dn_elt;
            OP_ATTN:  unit_done = udone || dn_attn;
            OP_LOAD:  unit_done = baca_kosong;
            OP_STORE: unit_done = !st_aktif && !st_go;
            default:  unit_done = 1'b1;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q <= Q_IDLE; cur <= 0; pc <= 0; st_busy <= 0; st_done <= 0; st_err <= 0;
            rq_go <= 0; rq_addr <= 0; rq_n <= 0; rq_dest <= 0; st_go <= 0; st_addr <= 0; st_n <= 0; st_src <= 0;
            go_conv <= 0; go_elt <= 0; go_attn <= 0; ld_a <= 0; udone <= 0;
            cyc_tot <= 0; cyc_conv <= 0; cyc_elt <= 0; cyc_attn <= 0; cyc_io <= 0;
        end else begin
            rq_go <= 1'b0; st_go <= 1'b0; go_conv <= 1'b0; go_elt <= 1'b0; go_attn <= 1'b0;
            if ((r_fire && m_axi_rresp != 2'b00) || (m_axi_bvalid && m_axi_bresp != 2'b00)) st_err <= 1'b1;
            if (st_busy) begin
                cyc_tot <= cyc_tot + 1;
                if (q == Q_WAIT && cur == OP_CONV) cyc_conv <= cyc_conv + 1;
                else if (q == Q_WAIT && (cur == OP_ADD || cur == OP_MP)) cyc_elt <= cyc_elt + 1;
                else if (q == Q_WAIT && cur == OP_ATTN) cyc_attn <= cyc_attn + 1;
                else cyc_io <= cyc_io + 1;
            end
            if (r_fire && rdest == D_LOAD) ld_a <= ld_a + 1;
            case (q)
            Q_IDLE: if (start_p) begin
                        q <= Q_FETCH; pc <= 0; st_busy <= 1'b1; st_done <= 1'b0; st_err <= 1'b0;
                        cyc_tot <= 0; cyc_conv <= 0; cyc_elt <= 0; cyc_attn <= 0; cyc_io <= 0;
                    end
            Q_FETCH: begin
                rq_go <= 1'b1; rq_addr <= A_W'(img_base + (64'(pc) << 7)); rq_n <= 8; rq_dest <= D_INST;
                q <= Q_WFETCH;
            end
            Q_WFETCH: if (!rq_go && r_left == 0 && outst == 0) q <= Q_DEC;
            Q_DEC: begin
                cur <= op;
                q <= Q_WAIT;
                case (op)
                    OP_CONV: begin
                        go_conv <= 1'b1;
                        rq_go <= 1'b1; rq_addr <= A_W'(img_base + 64'(inst[17])); rq_n <= inst[18] >> 4;
                        rq_dest <= D_BLOB;
                    end
                    OP_ADD, OP_MP: go_elt <= 1'b1;
                    OP_ATTN: go_attn <= 1'b1;
                    OP_LOAD: begin
                        rq_go <= 1'b1; rq_addr <= A_W'(regp + 64'(inst[17])); rq_n <= n_out;
                        rq_dest <= D_LOAD; ld_a <= AW'(inst[1]);
                    end
                    OP_STORE: begin
                        st_go <= 1'b1; st_addr <= A_W'(regp + 64'(inst[17])); st_n <= n_in0;
                        st_src <= AW'(inst[4]);
                    end
                    OP_END: begin q <= Q_IDLE; st_busy <= 1'b0; st_done <= 1'b1; end
                    default: begin q <= Q_IDLE; st_busy <= 1'b0; st_done <= 1'b1; st_err <= 1'b1; end
                endcase
            end
            Q_WAIT: begin
                if (dn_conv || dn_elt || dn_attn) udone <= 1'b1;
                if (unit_done && !go_conv && !go_elt && !go_attn) q <= Q_NEXT;
            end
            Q_NEXT: begin pc <= pc + 1; q <= Q_FETCH; udone <= 1'b0; end
            default: q <= Q_IDLE;
            endcase
        end
    end

    // ================================================================== multipleks port memori
    always_comb begin
        m_we = 1'b0; m_wa = '0; m_wd = '0; m_ra = '0;
        if (rdest == D_LOAD && r_fire) begin m_we = 1'b1; m_wa = ld_a; m_wd = m_axi_rdata; end
        else if (c_we) begin m_we = 1'b1; m_wa = c_wa; m_wd = c_wd; end
        else if (e_we) begin m_we = 1'b1; m_wa = e_wa; m_wd = e_wd; end
        else if (a_we) begin m_we = 1'b1; m_wa = a_wa; m_wd = a_wd; end
        if (st_aktif) m_ra = f_a;
        else case (cur)
            OP_CONV:       m_ra = c_ra;
            OP_ADD, OP_MP: m_ra = e_ra;
            default:       m_ra = a_ra;
        endcase
    end
endmodule
