`timescale 1ns/1ps
// Passive taps on Jose's unchanged two-frame AXI test. Hex is MSB first.
module capture;
    tb_axis_backbone_int8 tb();
    int input_fd, l4_fd, l5_fd, layer_fd[6];
    initial begin
        input_fd = $fopen("input.txt", "w");
        l4_fd = $fopen("axis_L4.txt", "w");
        l5_fd = $fopen("axis_L5.txt", "w");
        for (int i=0; i<6; i++)
            layer_fd[i] = $fopen($sformatf("L%0d.txt", i), "w");
    end
    always @(posedge tb.clk) if (tb.rst_n) begin
        if (tb.s_tvalid && tb.s_tready) $fdisplay(input_fd, "%h", tb.s_tdata);
        if (tb.dut.u_bb.v0 && tb.dut.u_bb.r0) $fdisplay(layer_fd[0], "%h", tb.dut.u_bb.s0);
        if (tb.dut.u_bb.v1 && tb.dut.u_bb.r1) $fdisplay(layer_fd[1], "%h", tb.dut.u_bb.s1);
        if (tb.dut.u_bb.v2 && tb.dut.u_bb.r2) $fdisplay(layer_fd[2], "%h", tb.dut.u_bb.s2);
        if (tb.dut.u_bb.v3 && tb.dut.u_bb.r3) $fdisplay(layer_fd[3], "%h", tb.dut.u_bb.s3);
        if (tb.dut.p3_valid && tb.dut.p3_ready) $fdisplay(layer_fd[4], "%h", tb.dut.p3_data);
        if (tb.dut.l5_valid && tb.dut.l5_ready) $fdisplay(layer_fd[5], "%h", tb.dut.l5_data);
        if (tb.p3_tvalid && tb.p3_tready) $fdisplay(l4_fd, "%h %b", tb.p3_tdata, tb.p3_tlast);
        if (tb.l5_tvalid && tb.l5_tready) $fdisplay(l5_fd, "%h %b", tb.l5_tdata, tb.l5_tlast);
    end
    assert property (@(posedge tb.clk) disable iff (!tb.rst_n)
        tb.p3_tvalid && !tb.p3_tready |=> tb.p3_tvalid && $stable({tb.p3_tdata,tb.p3_tlast}));
    assert property (@(posedge tb.clk) disable iff (!tb.rst_n)
        tb.l5_tvalid && !tb.l5_tready |=> tb.l5_tvalid && $stable({tb.l5_tdata,tb.l5_tlast}));
endmodule
