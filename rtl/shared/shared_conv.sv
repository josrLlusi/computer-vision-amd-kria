`timescale 1ns/1ps
// One descriptor at a time. Addresses are aligned byte addresses. Both reads
// and writes require one response. Reset flushes the engine AND its endpoint.
// All storage is local to one stripe, one eight-filter block and one LUT.
module shared_conv (
    input  wire clk, rst_n,
    input  wire cfg_valid,
    output wire cfg_ready,
    input  wire [8:0] cfg_h, cfg_w,
    input  wire [9:0] cfg_cin, cfg_cout,
    input  wire cfg_k3, cfg_stride2, cfg_dw,
    input  wire [7:0] cfg_zero,
    input  wire [31:0] cfg_input, cfg_weights, cfg_params, cfg_lut, cfg_output,
    output wire done_valid,
    input  wire done_ready,
    output reg [2:0] error,

    output wire req_valid, req_write,
    input  wire req_ready,
    output wire [31:0] req_addr,
    output wire [63:0] req_data,
    input  wire rsp_valid, rsp_error,
    output wire rsp_ready,
    input  wire [63:0] rsp_data
);
    localparam [4:0] IDLE=0, CHECK=1, TILE=2, FETCH=3, WAIT_R=4, PARAMS=5,
        FILTERS=6, BEGIN_GROUP=7, INIT=8, ISSUE=9, DRAIN=10,
        MULT=11, ROUND=12, SHIFT=13, LOOKUP=14, PACK=15,
        WRITE=16, WAIT_W=17, DONE=18;
    localparam [1:0] LUT=0, INPUTS=1, PARAM=2, WEIGHT=3;
    reg [4:0] state;
    reg [1:0] region;
    reg [8:0] h,w;
    reg [6:0] ciw,cow;                  // words per pixel
    reg [9:0] cout;
    reg k3,s2,dw,bad_cfg;
    reg [7:0] zi;
    reg [28:0] src,weights,params,lut_base,dst;
    reg [14:0] row_words;
    reg [12:0] block_words;
    reg [15:0] out_row;
    reg [9:0] tile_y;                   // first input center of this stripe
    reg [6:0] group_id;
    reg [28:0] weight_ptr,read_ptr,out_ptr;
    reg [12:0] load_idx,load_last;
    reg [9:0] cx,cy;                    // input center for current output
    reg [1:0] row_id;
    reg [12:0] row_start,center,tap_addr,wt_idx;
    reg [1:0] ky,kx;
    reg [6:0] chunk;
    reg [2:0] lane;
    reg [63:0] packed_out;

    assign cfg_ready = rst_n && state==IDLE;
    assign done_valid = rst_n && state==DONE;
    assign req_valid = rst_n && (state==FETCH || state==WRITE);
    assign req_write = state==WRITE;
    assign req_addr = {req_write ? out_ptr : read_ptr,3'b000};
    assign req_data = packed_out;
    assign rsp_ready = rst_n && (state==WAIT_R || state==WAIT_W);

    // At most 9 rows (4 centers spaced by two plus a one-pixel halo).
    // The last stripe reads only available physical rows.
    wire [9:0] step = s2 ? 10'd2 : 10'd1;
    wire [9:0] first_y = tile_y - ((k3 && tile_y!=0) ? 10'd1 : 10'd0);
    wire [9:0] past_y = tile_y + (s2 ? 10'd7 : 10'd4) + k3;
    wire [9:0] stripe_rows = ((past_y<h) ? past_y : {1'b0,h}) - first_y;
    wire [12:0] stripe_words = stripe_rows[3:0]*row_words[9:0];
    wire [12:0] row_delta = row_words[12:0] << s2;
    wire [12:0] col_delta = {6'b0,ciw} << s2;
    wire [12:0] row0 = (k3 && tile_y!=0) ? row_words[12:0] : 13'd0;
    wire [12:0] top_left = center - (k3 ? row_words[12:0]+ciw : 13'd0);
    wire [12:0] act_index = tap_addr + (dw ? group_id : chunk);
    wire pad = k3 && ((ky==0 && cy==0) || (ky==2 && cy+1>=h) ||
                      (kx==0 && cx==0) || (kx==2 && cx+1>=w));
    wire last_chunk = dw || chunk+1==ciw;
    wire last_word = last_chunk && (!k3 || (ky==2 && kx==2));
    wire last_lane = lane==7 || {group_id,lane}+1==cout;
    wire last_col = cx+step>=w;
    wire last_row = cy+step>=h;

    // Dedicated synchronous read ports. No reset on storage or RAM outputs.
    (* ram_style = "block" *) reg [63:0] stripe [0:8191];
    (* ram_style = "block" *) reg [63:0] filters [0:4607];
    reg [63:0] quant [0:7];
    reg [63:0] act_lut [0:31];
    reg [63:0] xr,wr,lut_word;
    wire [63:0] channel_par = quant[lane];
    reg [15:0] multiplier;
    reg [5:0] shift;
    reg signed [48:0] product,rounded,scaled;
    wire [7:0] pre = (scaled>49'sd127) ? 8'h7f :
                     (scaled< -49'sd128) ? 8'h80 : scaled[7:0];
    wire [7:0] lut_idx = pre ^ 8'h80;
    wire load = rsp_ready && rsp_valid && !rsp_error && state==WAIT_R;
    always @(posedge clk) begin
        if (load && region==INPUTS) stripe[load_idx] <= rsp_data;
        if (load && region==WEIGHT) filters[load_idx] <= rsp_data;
        if (load && region==PARAM) quant[load_idx[2:0]] <= rsp_data;
        if (load && region==LUT) act_lut[load_idx[4:0]] <= rsp_data;
        if (state==ISSUE) begin
            xr <= stripe[act_index];
            wr <= filters[wt_idx];
        end
        lut_word <= act_lut[lut_idx[7:3]];
    end

    reg rd_valid,rd_last,rd_pad;
    always @(posedge clk) begin
        rd_valid <= rst_n && state==ISSUE;
        rd_last <= last_word;
        rd_pad <= pad;
    end
    wire signed [31:0] acc;
    wire overflow,finishing;
    int8_mac8 mac(.clk(clk),.rst_n(rst_n),.clear(state==INIT),.bias(channel_par[31:0]),
        .valid(rd_valid),.last(rd_last),.pad(rd_pad),.depthwise(dw),.lane(lane),
        .zero(zi),.x(xr),.w(wr),.acc(acc),.overflow(overflow),.finishing(finishing));

    // Dense weights are [output lane][ky][kx][input word]. Depthwise
    // shares one tap word across the output lanes of its group.
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            error <= 0;
        end else begin
            case (state)
            IDLE: if (cfg_valid) begin
                h <= cfg_h;
                w <= cfg_w;
                ciw <= cfg_cin[9:3] + (|cfg_cin[2:0]);
                cow <= cfg_cout[9:3] + (|cfg_cout[2:0]);
                cout <= cfg_cout;
                k3 <= cfg_k3;
                s2 <= cfg_stride2;
                dw <= cfg_dw;
                zi <= cfg_zero;
                src <= cfg_input[31:3];
                dst <= cfg_output[31:3];
                weights <= cfg_weights[31:3];
                params <= cfg_params[31:3];
                lut_base <= cfg_lut[31:3];
                bad_cfg <= cfg_h==0 || cfg_h>256 || cfg_w==0 || cfg_w>256 ||
                    cfg_cin==0 || cfg_cin>512 || cfg_cout==0 || cfg_cout>512 ||
                    (cfg_dw && cfg_cin!=cfg_cout) ||
                    |{cfg_input[2:0],cfg_weights[2:0],cfg_params[2:0],cfg_lut[2:0],cfg_output[2:0]};
                error <= 0;
                state <= CHECK;
            end
            CHECK: begin
                row_words <= w*ciw;
                out_row <= ((w+s2)>>s2)*cow;
                block_words <= (k3 ? 13'd9 : 13'd1)*(dw ? 13'd1 : ({6'b0,ciw}<<3));
                tile_y <= 0;
                region <= LUT;
                read_ptr <= lut_base;
                load_idx <= 0;
                load_last <= 31;
                if (bad_cfg || w*ciw>896) begin
                    error <= 1;
                    state <= DONE;
                end else state <= FETCH;
            end
            TILE: begin
                read_ptr <= src + first_y*row_words[9:0];
                region <= INPUTS;
                load_idx <= 0;
                load_last <= stripe_words-1'b1;
                group_id <= 0;
                weight_ptr <= weights;
                state <= FETCH;
            end
            PARAMS: begin
                read_ptr <= params + {group_id,3'b0};
                region <= PARAM;
                load_idx <= 0;
                load_last <= 7;
                state <= FETCH;
            end
            FILTERS: begin
                read_ptr <= weight_ptr;
                region <= WEIGHT;
                load_idx <= 0;
                load_last <= block_words-1'b1;
                state <= FETCH;
            end
            FETCH: if (req_ready) state <= WAIT_R;
            WAIT_R: if (rsp_valid) begin
                if (rsp_error) begin
                    error <= 2;
                    state <= DONE;
                end else if (region==PARAM && (rsp_data[53:48]==0 || rsp_data[53:48]>40)) begin
                    error <= 3;
                    state <= DONE;
                end else if (load_idx==load_last) begin
                    case (region)
                    LUT: state <= TILE;
                    INPUTS: state <= PARAMS;
                    PARAM: state <= FILTERS;
                    WEIGHT: state <= BEGIN_GROUP;
                    endcase
                end else begin
                    read_ptr <= read_ptr+1'b1;
                    load_idx <= load_idx+1'b1;
                    state <= FETCH;
                end
            end
            BEGIN_GROUP: begin
                row_id <= 0;
                cy <= tile_y;
                cx <= 0;
                center <= row0;
                row_start <= row0;
                out_ptr <= dst+group_id;
                packed_out <= 0;
                lane <= 0;
                wt_idx <= 0;
                state <= INIT;
            end
            INIT: begin
                multiplier <= channel_par[47:32];
                shift <= channel_par[53:48];
                tap_addr <= top_left;
                chunk <= 0;
                ky <= 0;
                kx <= 0;
                state <= ISSUE;
            end
            ISSUE: begin
                wt_idx <= wt_idx+1'b1;
                if (last_word) state <= DRAIN;
                else if (!last_chunk) chunk <= chunk+1'b1;
                else begin
                    chunk <= 0;
                    if (kx==2) begin
                        kx <= 0;
                        ky <= ky+1'b1;
                        tap_addr <= tap_addr+row_words[12:0]-({6'b0,ciw}<<1);
                    end else begin
                        kx <= kx+1'b1;
                        tap_addr <= tap_addr+ciw;
                    end
                end
            end
            DRAIN: if (finishing) state <= MULT;
            MULT: begin
                product <= acc * $signed({1'b0,multiplier});
                state <= ROUND;
            end
            ROUND: begin
                rounded <= product+(49'sd1 <<< (shift-1));
                state <= SHIFT;
            end
            SHIFT: begin
                scaled <= rounded >>> shift;
                state <= LOOKUP;
            end
            LOOKUP: state <= PACK;
            PACK: begin
                packed_out[lane*8+:8] <= lut_word[lut_idx[2:0]*8+:8];
                if (last_lane) state <= WRITE;
                else begin
                    lane <= lane+1'b1;
                    if (dw) wt_idx <= 0;
                    state <= INIT;
                end
            end
            WRITE: if (req_ready) state <= WAIT_W;
            WAIT_W: if (rsp_valid) begin
                if (rsp_error) begin
                    error <= 2;
                    state <= DONE;
                end else if (last_col && (last_row || row_id==3)) begin
                    if (group_id+1<cow) begin
                        group_id <= group_id+1'b1;
                        weight_ptr <= weight_ptr+block_words;
                        state <= PARAMS;
                    end else if (!last_row) begin
                        tile_y <= cy+step;
                        dst <= dst+({13'b0,out_row}<<2);
                        state <= TILE;
                    end else state <= DONE;
                end else begin
                    out_ptr <= out_ptr+cow;
                    packed_out <= 0;
                    lane <= 0;
                    wt_idx <= 0;
                    if (last_col) begin
                        cx <= 0;
                        cy <= cy+step;
                        row_id <= row_id+1'b1;
                        center <= row_start+row_delta;
                        row_start <= row_start+row_delta;
                    end else begin
                        cx <= cx+step;
                        center <= center+col_delta;
                    end
                    state <= INIT;
                end
            end
            DONE: if (done_ready) state <= IDLE;
            default: state <= IDLE;
            endcase
            if ((state==ISSUE || state==DRAIN) && overflow) begin
                error <= 4;
                state <= DONE;
            end
        end
    end
endmodule
