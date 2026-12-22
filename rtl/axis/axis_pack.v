// ==========================================================================
// axis_pack.v - AXI-Stream 32-bit -> beat lebar N x 32 bit (valid/ready)
//
// Word ke-i yang masuk ditaruh di bit [i*32 +: 32], jadi word pertama (saluran 0)
// berada di LSB. Urutan ini sama dengan file tb_input.hex (satu word per saluran,
// piksel demi piksel). TLAST masukan diabaikan; batas frame diatur oleh modul hilir.
// ==========================================================================
module axis_pack #(
    parameter integer N = 4
)(
    input  wire              aclk,
    input  wire              aresetn,

    input  wire [31:0]       s_axis_tdata,
    input  wire              s_axis_tvalid,
    output wire              s_axis_tready,

    output reg  [N*32-1:0]   out_data,
    output reg               out_valid,
    input  wire              out_ready
);
    localparam integer CW = (N > 1) ? $clog2(N) : 1;

    reg [CW-1:0] cnt;

    assign s_axis_tready = !out_valid;

    always @(posedge aclk) begin
        if (!aresetn) begin
            cnt       <= {CW{1'b0}};
            out_valid <= 1'b0;
            out_data  <= {N*32{1'b0}};
        end else begin
            if (out_valid && out_ready)
                out_valid <= 1'b0;

            if (s_axis_tvalid && s_axis_tready) begin
                out_data[cnt*32 +: 32] <= s_axis_tdata;
                if (cnt == N - 1) begin
                    cnt       <= {CW{1'b0}};
                    out_valid <= 1'b1;
                end else begin
                    cnt <= cnt + 1'b1;
                end
            end
        end
    end
endmodule
