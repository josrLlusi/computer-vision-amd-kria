// ============================================================================
// t2_attn - unit attention mesin tahap 2 (C2PSA L10 dan PSA L22), bit-exact dengan scripts/int8/prog_neck.py
//
// Instruksi ATTN (opcode 4): ref masukan 0 = q, 1 = k, 2 = v (int8 simetris, HWC), N = Ho*Wo piksel.
// Untuk tiap kepala h dan baris query i:
//   S[j]  = sum_d q[h*kd+d][i] * k[h*kd+d][j]                     (int32)
//   t[j]  = clip(((S[j] - max_j S) * Me + 2^(She-1)) >>> She, -255, 0)
//   e[j]  = EXP_LUT[t[j] + 255]                                    (u15, 32767*exp(t/16))
//   R     = (2^30 + tot/2) / tot,   tot = sum_j e[j]               (pembagi berurutan 32 siklus)
//   p[j]  = min((e[j]*R + 2^14) >> 15, 32767)
//   o[c]  = sum_j v[h*hd+c][j] * p[j]
//   y     = clip(((o*Mo + 2^(Sho-1)) >>> Sho) + zo, -128, 127)   -> keluaran saluran h*hd+c, piksel i
//
// Antarmuka memori aktivasi sama dengan t2_conv / t2_elt. Satu baca per siklus:
//   fase Q (kd/16 baca), S (N*kd/16 baca, 16 MAC/siklus), E (N siklus, tanpa baca), bagi (32 siklus),
//   O (N*hd/16 baca, 16 MAC/siklus). Requant keluaran serial 1 lajur/siklus, tumpang tindih dengan fase O.
// Penyangga S/e: NMAX word (BRAM). Syarat: N <= NMAX, N >= 20 (requant serial selesai sebelum word berikutnya),
// kd <= 64, ref masukan tanpa upsample.
// ============================================================================
`timescale 1ns / 1ps

module t2_attn #(
    parameter int AW     = 15,
    parameter int RD_LAT = 2,
    parameter int NMAX   = 256
)(
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,
    input  logic [31:0]  inst [0:31],
    output logic         busy,
    output logic         done,
    output logic          rd_en,
    output logic [AW-1:0] rd_addr,
    input  logic [127:0]  rd_data,
    output logic          wr_en,
    output logic [AW-1:0] wr_addr,
    output logic [127:0]  wr_data,
    output logic [31:0]   n_siklus
);
    localparam int NB = $clog2(NMAX);

    localparam logic [14:0] EXPT [0:255] = '{
        15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0,
        15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0,
        15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0,
        15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0,
        15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd0, 15'd1, 15'd1,
        15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1, 15'd1,
        15'd2, 15'd2, 15'd2, 15'd2, 15'd2, 15'd2, 15'd2, 15'd2, 15'd3, 15'd3, 15'd3, 15'd3, 15'd3, 15'd4, 15'd4, 15'd4,
        15'd4, 15'd5, 15'd5, 15'd5, 15'd6, 15'd6, 15'd6, 15'd7, 15'd7, 15'd8, 15'd8, 15'd9, 15'd9, 15'd10, 15'd10, 15'd11,
        15'd12, 15'd12, 15'd13, 15'd14, 15'd15, 15'd16, 15'd17, 15'd18, 15'd19, 15'd21, 15'd22, 15'd23, 15'd25, 15'd26, 15'd28, 15'd30,
        15'd32, 15'd34, 15'd36, 15'd38, 15'd41, 15'd43, 15'd46, 15'd49, 15'd52, 15'd56, 15'd59, 15'd63, 15'd67, 15'd72, 15'd76, 15'd81,
        15'd86, 15'd92, 15'd98, 15'd104, 15'd111, 15'd118, 15'd126, 15'd134, 15'd143, 15'd152, 15'd162, 15'd172, 15'd183, 15'd195, 15'd207, 15'd221,
        15'd235, 15'd250, 15'd266, 15'd283, 15'd302, 15'd321, 15'd342, 15'd364, 15'd387, 15'd412, 15'd439, 15'd467, 15'd498, 15'd530, 15'd564, 15'd600,
        15'd639, 15'd680, 15'd724, 15'd771, 15'd820, 15'd873, 15'd930, 15'd989, 15'd1053, 15'd1121, 15'd1194, 15'd1271, 15'd1352, 15'd1440, 15'd1533, 15'd1631,
        15'd1737, 15'd1849, 15'd1968, 15'd2095, 15'd2230, 15'd2374, 15'd2527, 15'd2690, 15'd2863, 15'd3048, 15'd3244, 15'd3454, 15'd3676, 15'd3913, 15'd4166, 15'd4435,
        15'd4721, 15'd5025, 15'd5349, 15'd5694, 15'd6061, 15'd6452, 15'd6868, 15'd7311, 15'd7783, 15'd8285, 15'd8819, 15'd9388, 15'd9993, 15'd10638, 15'd11324, 15'd12054,
        15'd12832, 15'd13659, 15'd14540, 15'd15478, 15'd16476, 15'd17539, 15'd18670, 15'd19874, 15'd21156, 15'd22520, 15'd23973, 15'd25519, 15'd27165, 15'd28917, 15'd30782, 15'd32767
    };

    // ------------------------------------------------------------------ dekode instruksi
    logic [AW-1:0] obase, bq, bk, bv;
    logic [7:0]  ocw, cwq, cwk, cwv, offq, offk, offv;
    logic [15:0] Ho, Wo;
    logic [7:0]  nh;
    logic [3:0]  kdw, hdw;
    logic [16:0] me, mo;
    logic [5:0]  she, sho;
    logic signed [7:0] zo;
    always_comb begin
        obase = AW'(inst[1]);   ocw = inst[2][7:0];
        Ho = inst[3][31:16];    Wo = inst[3][15:0];
        bq = AW'(inst[4]);      cwq = inst[5][7:0];  offq = inst[5][15:8];
        bk = AW'(inst[7]);      cwk = inst[8][7:0];  offk = inst[8][15:8];
        bv = AW'(inst[10]);     cwv = inst[11][7:0]; offv = inst[11][15:8];
        nh  = inst[16][7:0];
        kdw = inst[16][15:12];  // kd / 16
        hdw = inst[16][23:20];  // hd / 16
        me  = inst[17][16:0];
        she = inst[18][5:0];
        sho = inst[18][13:8];
        zo  = inst[18][23:16];
        mo  = inst[19][16:0];
    end
    logic [NB:0]  N;
    logic [31:0]  ntotal;
    assign N      = (NB+1)'(Ho * Wo);
    assign ntotal = nh * hdw * N;

    // ------------------------------------------------------------------ token
    localparam logic [1:0] T_Q = 2'd0, T_S = 2'd1, T_E = 2'd2, T_O = 2'd3;
    typedef struct packed {
        logic          v, rd, first, last;
        logic [1:0]    tag;
        logic [3:0]    c;
        logic [NB-1:0] j;
        logic [AW-1:0] oaddr;
    } tok_t;
    tok_t A;
    tok_t D [1:RD_LAT];

    // ------------------------------------------------------------------ FSM issue
    typedef enum logic [3:0] {S_IDLE, S_Q, S_S, S_WS, S_E, S_WE, S_DIV, S_O, S_FIN, S_DONE} st_t;
    st_t fsm;
    assign busy = (fsm != S_IDLE);

    logic [7:0]    h;
    logic [NB:0]   i, j;
    logic [3:0]    c, cc;
    logic [AW-1:0] hk, hv;          // h*kd/16, h*hd/16
    logic [AW-1:0] iq, io;          // i*cwq, i*ocw
    logic [AW-1:0] jp;              // penunjuk alamat piksel j
    logic [AW-1:0] A_addr;
    logic [NB:0]   s_pend, e_pend;
    logic          s_wr, e_wr;      // dari jalur data
    logic          div_go, div_done;
    logic [31:0]   n_tulis;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fsm <= S_IDLE; done <= 1'b0; A <= '0; A_addr <= '0;
            h <= 0; i <= 0; j <= 0; c <= 0; cc <= 0; hk <= 0; hv <= 0; iq <= 0; io <= 0; jp <= 0;
            s_pend <= 0; e_pend <= 0; div_go <= 1'b0; n_siklus <= 0;
        end else begin
            logic inc_s, inc_e;
            inc_s = 1'b0; inc_e = 1'b0;
            done <= 1'b0; div_go <= 1'b0;
            A.v <= 1'b0; A.rd <= 1'b0;
            if (fsm != S_IDLE && fsm != S_DONE) n_siklus <= n_siklus + 1;
            case (fsm)
            S_IDLE: if (start) begin
                        fsm <= S_Q; n_siklus <= 0;
                        h <= 0; i <= 0; c <= 0; hk <= 0; hv <= 0; iq <= 0; io <= 0;
                    end
            S_Q: begin
                A.v <= 1'b1; A.rd <= 1'b1; A.tag <= T_Q; A.c <= c;
                A_addr <= bq + iq + offq + hk + c;
                if (c == kdw - 1) begin
                    c <= 0; j <= 0; jp <= bk + offk + hk; fsm <= S_S;
                end else c <= c + 1;
            end
            S_S: begin
                A.v <= 1'b1; A.rd <= 1'b1; A.tag <= T_S; A.c <= c; A.j <= j[NB-1:0];
                A.first <= (c == 0); A.last <= (c == kdw - 1);
                A_addr <= jp + c;
                if (c == kdw - 1) begin
                    inc_s = 1'b1;
                    c <= 0; jp <= jp + cwk;
                    if (j == N - 1) fsm <= S_WS;
                    else j <= j + 1;
                end else c <= c + 1;
            end
            S_WS: if (s_pend == 0) begin fsm <= S_E; j <= 0; end
            S_E: begin
                A.v <= 1'b1; A.tag <= T_E; A.j <= j[NB-1:0]; A.first <= (j == 0);
                inc_e = 1'b1;
                if (j == N - 1) fsm <= S_WE;
                else j <= j + 1;
            end
            S_WE: if (e_pend == 0) begin fsm <= S_DIV; div_go <= 1'b1; end
            S_DIV: if (div_done) begin
                       fsm <= S_O; cc <= 0; j <= 0; jp <= bv + offv + hv;
                   end
            S_O: begin
                A.v <= 1'b1; A.rd <= 1'b1; A.tag <= T_O; A.j <= j[NB-1:0];
                A.first <= (j == 0); A.last <= (j == N - 1);
                A.oaddr <= obase + io + hv + cc;
                A_addr <= jp;
                if (j == N - 1) begin
                    j <= 0;
                    if (cc == hdw - 1) begin
                        cc <= 0;
                        if (i == N - 1) begin
                            i <= 0; iq <= 0; io <= 0;
                            if (h == nh - 1) fsm <= S_FIN;
                            else begin h <= h + 1; hk <= hk + kdw; hv <= hv + hdw; fsm <= S_Q; end
                        end else begin
                            i <= i + 1; iq <= iq + cwq; io <= io + ocw; fsm <= S_Q;
                        end
                    end else begin
                        cc <= cc + 1; jp <= bv + offv + hv + cc + 1;
                    end
                end else begin
                    j <= j + 1; jp <= jp + cwv;
                end
            end
            S_FIN: if (n_tulis == ntotal) fsm <= S_DONE;
            S_DONE: begin done <= 1'b1; fsm <= S_IDLE; end
            default: fsm <= S_IDLE;
            endcase
            s_pend <= s_pend + inc_s - s_wr;
            e_pend <= e_pend + inc_e - e_wr;
        end
    end
    assign rd_en   = A.v && A.rd;
    assign rd_addr = A_addr;

    // ------------------------------------------------------------------ penyangga S / e (BRAM)
    (* ram_style = "block" *) logic [31:0] sbuf [0:NMAX-1];
    logic          sb_we;
    logic [NB-1:0] sb_wa;
    logic [31:0]   sb_wd;
    logic [31:0]   sbd [1:RD_LAT];
    always_ff @(posedge clk) begin
        if (sb_we) sbuf[sb_wa] <= sb_wd;
        sbd[1] <= sbuf[A.j];
        for (int k = 2; k <= RD_LAT; k++) sbd[k] <= sbd[k-1];
    end

    // ------------------------------------------------------------------ tunda token sampai data tiba
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) for (int k = 1; k <= RD_LAT; k++) D[k] <= '0;
        else begin
            D[1] <= A;
            for (int k = 2; k <= RD_LAT; k++) D[k] <= D[k-1];
        end
    end
    tok_t T;
    assign T = D[RD_LAT];
    wire tq = T.v && (T.tag == T_Q);
    wire ts = T.v && (T.tag == T_S);
    wire te = T.v && (T.tag == T_E);
    wire to = T.v && (T.tag == T_O);

    // ------------------------------------------------------------------ fase Q
    logic [127:0] qreg [0:3];
    always_ff @(posedge clk) if (tq) qreg[T.c[1:0]] <= rd_data;

    // ------------------------------------------------------------------ fase S: dot 16 lajur
    (* use_dsp = "yes" *) logic signed [15:0] sp [0:15];
    logic signed [17:0] sg4 [0:3];
    logic signed [19:0] sdot;
    logic signed [31:0] sacc, smax;
    logic          s1_v, s2_v, s3_v, s1_f, s2_f, s3_f, s1_l, s2_l, s3_l;
    logic [NB-1:0] s1_j, s2_j, s3_j;
    always_ff @(posedge clk) begin
        for (int l = 0; l < 16; l++)
            sp[l] <= $signed(qreg[T.c[1:0]][8*l +: 8]) * $signed(rd_data[8*l +: 8]);
        for (int g = 0; g < 4; g++)
            sg4[g] <= 18'(sp[4*g]) + 18'(sp[4*g+1]) + 18'(sp[4*g+2]) + 18'(sp[4*g+3]);
        sdot <= 20'(sg4[0]) + 20'(sg4[1]) + 20'(sg4[2]) + 20'(sg4[3]);
        s1_j <= T.j; s2_j <= s1_j; s3_j <= s2_j;
        s1_f <= T.first; s2_f <= s1_f; s3_f <= s2_f;
        s1_l <= T.last;  s2_l <= s1_l; s3_l <= s2_l;
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin s1_v <= 0; s2_v <= 0; s3_v <= 0; end
        else begin s1_v <= ts; s2_v <= s1_v; s3_v <= s2_v; end
    end

    // ------------------------------------------------------------------ fase E: e = EXP_LUT[t + 255]
    logic signed [32:0] e1_d;
    logic signed [49:0] e2_m;
    logic signed [49:0] e3_r;
    logic [7:0]    e4_idx;
    logic          e1_v, e2_v, e3_v, e4_v, e1_f, e2_f, e3_f, e4_f;
    logic [NB-1:0] e1_j, e2_j, e3_j, e4_j;
    logic [31:0]   etot;
    logic signed [49:0] rnd_e;
    assign rnd_e = (she == 0) ? 50'sd0 : (50'sd1 <<< (she - 1));
    always_ff @(posedge clk) begin
        e1_d <= $signed({sbd[RD_LAT][31], sbd[RD_LAT]}) - $signed({smax[31], smax});
        e2_m <= e1_d * $signed({1'b0, me});
        e3_r <= (e2_m + rnd_e) >>> she;
        e4_idx <= (e3_r < -50'sd255) ? 8'd0 : (e3_r > 0) ? 8'd255 : 8'(e3_r + 50'sd255);
        e1_j <= T.j; e2_j <= e1_j; e3_j <= e2_j; e4_j <= e3_j;
        e1_f <= T.first; e2_f <= e1_f; e3_f <= e2_f; e4_f <= e3_f;
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin e1_v <= 0; e2_v <= 0; e3_v <= 0; e4_v <= 0; end
        else begin e1_v <= te; e2_v <= e1_v; e3_v <= e2_v; e4_v <= e3_v; end
    end

    // tulis S / e ke penyangga, maks, total
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sacc <= 0; smax <= 0; etot <= 0; s_wr <= 0; e_wr <= 0;
            sb_we <= 0; sb_wa <= 0; sb_wd <= 0;
        end else begin
            logic signed [31:0] nacc;
            logic [14:0] ev;
            s_wr <= 1'b0; e_wr <= 1'b0; sb_we <= 1'b0;
            nacc = (s3_f ? 32'sd0 : sacc) + 32'(sdot);
            if (s3_v) begin
                sacc <= nacc;
                if (s3_l) begin
                    sb_we <= 1'b1; sb_wa <= s3_j; sb_wd <= nacc; s_wr <= 1'b1;
                    smax  <= (s3_j == 0 || nacc > smax) ? nacc : smax;
                end
            end
            ev = EXPT[e4_idx];
            if (e4_v) begin
                sb_we <= 1'b1; sb_wa <= e4_j; sb_wd <= {17'd0, ev}; e_wr <= 1'b1;
                etot  <= (e4_f ? 32'd0 : etot) + ev;
            end
        end
    end

    // ------------------------------------------------------------------ pembagi R = (2^30 + tot/2) / tot
    logic [31:0] dv_num, dv_q, dv_rem, Rq;
    logic [5:0]  dv_k;
    logic        dv_busy;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dv_num <= 0; dv_q <= 0; dv_rem <= 0; Rq <= 0; dv_k <= 0; dv_busy <= 0; div_done <= 0;
        end else begin
            div_done <= 1'b0;
            if (div_go) begin
                dv_num <= 32'h4000_0000 + (etot >> 1); dv_q <= 0; dv_rem <= 0; dv_k <= 6'd31; dv_busy <= 1'b1;
            end else if (dv_busy) begin
                logic [32:0] r2;
                r2 = {dv_rem, dv_num[dv_k[4:0]]};
                if (r2 >= {1'b0, etot}) begin
                    dv_rem <= 32'(r2 - {1'b0, etot});
                    dv_q[dv_k[4:0]] <= 1'b1;
                end else dv_rem <= r2[31:0];
                if (dv_k == 0) begin dv_busy <= 1'b0; div_done <= 1'b1; Rq <= {dv_q[31:1], (r2 >= {1'b0, etot})}; end
                else dv_k <= dv_k - 1;
            end
        end
    end

    // ------------------------------------------------------------------ fase O: o[c] += v[c] * p
    logic [47:0]  o1_er;
    logic [15:0]  o2_p;
    logic [127:0] o1_v, o2_v;
    (* use_dsp = "yes" *) logic signed [31:0] oacc [0:15];
    logic          o1_ok, o2_ok, o3_ok, o1_f, o2_f, o1_l, o2_l, o3_l;
    logic [AW-1:0] o1_a, o2_a, o3_a;
    always_ff @(posedge clk) begin
        o1_er <= 48'(sbd[RD_LAT][15:0]) * 48'(Rq);
        o1_v  <= rd_data;
        begin
            logic [47:0] pr;
            pr = (o1_er + 48'd16384) >> 15;
            o2_p <= (pr > 48'd32767) ? 16'd32767 : pr[15:0];
        end
        o2_v <= o1_v;
        if (o2_ok)
            for (int l = 0; l < 16; l++)
                oacc[l] <= (o2_f ? 32'sd0 : oacc[l]) + $signed(o2_v[8*l +: 8]) * $signed({1'b0, o2_p});
        o1_f <= T.first; o2_f <= o1_f;
        o1_l <= T.last;  o2_l <= o1_l; o3_l <= o2_l;
        o1_a <= T.oaddr; o2_a <= o1_a; o3_a <= o2_a;
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin o1_ok <= 0; o2_ok <= 0; o3_ok <= 0; end
        else begin o1_ok <= to; o2_ok <= o1_ok; o3_ok <= o2_ok; end
    end

    // ------------------------------------------------------------------ requant serial 1 lajur/siklus
    logic signed [31:0] rq_hold [0:15];
    logic [AW-1:0] rq_addr;
    logic          rq_busy;
    logic [3:0]    rq_l;
    logic signed [49:0] r1_m, r2_s;
    logic          r1_v, r2_v, r1_last, r2_last;
    logic [3:0]    r1_l, r2_l;
    logic [AW-1:0] r1_a, r2_a;
    logic [119:0]  obuf;
    logic signed [49:0] rnd_o;
    assign rnd_o = (sho == 0) ? 50'sd0 : (50'sd1 <<< (sho - 1));
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_busy <= 0; rq_l <= 0; rq_addr <= 0; r1_v <= 0; r2_v <= 0;
            wr_en <= 0; wr_addr <= 0; wr_data <= 0; n_tulis <= 0; obuf <= 0;
        end else begin
            wr_en <= 1'b0;
            if (fsm == S_IDLE && start) n_tulis <= 0;
            if (o3_ok && o3_l) begin
                for (int l = 0; l < 16; l++) rq_hold[l] <= oacc[l];
                rq_addr <= o3_a; rq_busy <= 1'b1; rq_l <= 0;
            end else if (rq_busy) begin
                rq_l <= rq_l + 1;
                if (rq_l == 15) rq_busy <= 1'b0;
            end
            // R1: kali, R2: geser, R3: + zo, klip, rakit word
            r1_v <= rq_busy; r1_l <= rq_l; r1_a <= rq_addr;
            r1_m <= 50'(rq_hold[rq_l]) * $signed({1'b0, mo});
            r2_v <= r1_v; r2_l <= r1_l; r2_a <= r1_a;
            r2_s <= (r1_m + rnd_o) >>> sho;
            if (r2_v) begin
                logic signed [49:0] t;
                logic [7:0] b;
                t = r2_s + zo;
                b = (t > 127) ? 8'h7f : (t < -128) ? 8'h80 : t[7:0];
                if (r2_l == 15) begin
                    wr_en <= 1'b1; wr_addr <= r2_a; wr_data <= {b, obuf}; n_tulis <= n_tulis + 1;
                end else obuf[8*r2_l +: 8] <= b;
            end
        end
    end
endmodule
