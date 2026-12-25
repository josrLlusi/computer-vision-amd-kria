`timescale 1ns/1ps
// One signed eight-product tree for both modes. Depthwise selects one product
// from the same multipliers. All tags advance with the synchronous RAM data.
module int8_mac8 (
    input  wire clk, rst_n,
    input  wire clear,
    input  wire signed [31:0] bias,
    input  wire valid, last, pad, depthwise,
    input  wire [2:0] lane,
    input  wire [7:0] zero,
    input  wire [63:0] x, w,
    output reg signed [31:0] acc,
    output wire overflow, finishing
);
    reg signed [15:0] mul [0:7];
    reg signed [16:0] pair_sum [0:3];
    reg signed [18:0] dot;
    reg [2:0] v, tail;
    genvar j;
    generate
        for (j=0;j<8;j=j+1) begin : products
            wire signed [7:0] a = pad ? zero : x[j*8+:8];
            wire signed [7:0] b = w[j*8+:8];
            always @(posedge clk)
                mul[j] <= (depthwise && lane!=j) ? 16'sd0 : a*b;
        end
        for (j=0;j<4;j=j+1) begin : pairs
            always @(posedge clk) pair_sum[j] <= mul[2*j]+mul[2*j+1];
        end
    endgenerate
    wire signed [32:0] total = acc + dot;
    assign overflow = v[2] && (total[32]!=total[31]);
    assign finishing = v[2] && tail[2];
    always @(posedge clk) begin
        dot <= pair_sum[0]+pair_sum[1]+pair_sum[2]+pair_sum[3];
        if (!rst_n || clear) begin
            v <= 0;
            tail <= 0;
            acc <= bias;
        end else begin
            v <= {v[1:0],valid};
            tail <= {tail[1:0],last};
            if (v[2]) acc <= total[31:0];
        end
    end
endmodule
