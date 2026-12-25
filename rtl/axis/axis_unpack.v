// ==========================================================================
// axis_unpack.v - beat lebar N x 32 bit -> AXI-Stream 32-bit dengan TLAST
//
// Word dikirim mulai dari bit [31:0] (saluran 0). TLAST aktif pada word terakhir
// dari beat ke-BEATS_PER_FRAME, sehingga AXI DMA (S2MM) menutup transfer per frame.
// ==========================================================================
module axis_unpack #(
    parameter integer N               = 4,
    parameter integer BEATS_PER_FRAME = 64
)(
    input  wire              aclk,
    input  wire              aresetn,

    input  wire [N*32-1:0]   in_data,
    input  wire              in_valid,
    output wire              in_ready,

    output wire [31:0]       m_axis_tdata,
    output wire              m_axis_tvalid,
    input  wire              m_axis_tready,
    output wire              m_axis_tlast
);
    localparam integer CW = (N > 1) ? $clog2(N) : 1;
    localparam integer BW = (BEATS_PER_FRAME > 1) ? $clog2(BEATS_PER_FRAME) : 1;

    reg [N*32-1:0] buf_data;
    reg            busy;
    reg [CW-1:0]   idx;
    reg [BW-1:0]   beat;

    assign in_ready      = !busy;
    assign m_axis_tvalid = busy;
    assign m_axis_tdata  = buf_data[idx*32 +: 32];
    assign m_axis_tlast  = busy && (idx == N - 1) && (beat == BEATS_PER_FRAME - 1);

    always @(posedge aclk) begin
        if (!aresetn) begin
            busy     <= 1'b0;
            idx      <= {CW{1'b0}};
            beat     <= {BW{1'b0}};
            buf_data <= {N*32{1'b0}};
        end else if (!busy) begin
            if (in_valid) begin
                buf_data <= in_data;
                busy     <= 1'b1;
                idx      <= {CW{1'b0}};
            end
        end else if (m_axis_tready) begin
            if (idx == N - 1) begin
                busy <= 1'b0;
                beat <= (beat == BEATS_PER_FRAME - 1) ? {BW{1'b0}} : beat + 1'b1;
            end else begin
                idx <= idx + 1'b1;
            end
        end
    end
endmodule
