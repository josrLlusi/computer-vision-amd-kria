`timescale 1ns/1ps
// See PHASE_1C_BRIDGE_FIX.md. LOCAL_BASE=1 reproduces the old base error.
// Real yolo_top, Head and memories. Only the six upstream modules are shells.
module tb_yolo_bridge #(
    parameter bit LOCAL_BASE = 0,
    parameter int WAW = 15
);
    logic clk = 0, rst_n = 0, host = 0;
    always #5 clk = ~clk;
    logic [17:0] ha = 0;
    logic [31:0] hd = 0;
    wire busy;
    yolo_top #(.IMG(32), .P3_ACT_BASE(0),
        .P4_ACT_BASE(LOCAL_BASE ? 128 : 512), .P5_ACT_BASE(LOCAL_BASE ? 160 : 640),
        .WAW(WAW), .D_WGT(18760), .D_ACT(1024), .D_PAR(1883),
        .D_LUT(4608), .D_BOX(512)) dut (
        .clk(clk), .rst_n(rst_n), .pixel_in(96'b0), .valid_in(1'b0), .ready_in(),
        .host_en(host), .host_we(host), .host_win(3'd2), .host_waddr(ha),
        .host_wdata(hd), .host_rdata(), .head_busy(busy), .head_done(),
        .n_rows(), .head_cycles());

    `define ACT dut.u_head_core.u_act
    `define WGT dut.u_head_core.u_wgt
    bit second_frame = 0;
    // One unique 32-bit tag per expected host address. Vary low fractional bits too.
    function automatic logic [31:0] tag(input integer a);
        tag = (second_frame ? 32'hffffffff : 32'h0) ^ {8'h81 ^ a[7:0], 8'h5a + a[7:0], 8'h30 + a[15:8], a[7:0]};
    endfunction
    function automatic logic [4095:0] pixel(input integer base);
        logic [31:0] word_data;
        for (int j=0; j<64; j++) begin
            word_data = tag(base+j);
            for (int k=0; k<4; k++)
                pixel[(4*j+k)*16+:16] = {word_data[8*k+:8],8'hd3 ^ j[7:0]};
        end
    endfunction

    logic [2:0] offer = 0;
    wire [2:0] ready = {dut.head_large_ready,dut.head_medium_ready,dut.head_small_ready};
    wire [2:0] fire = ready & offer;
    logic [4095:0] s, m, l;
    integer mode, n3=0, n4=0, n5=0, cycle=0, stalls=0, starts=0;
    integer queue_addr[0:767], queued=0, intents=0, writes=0, dropped=0;
    integer bad_addr=0, bad_data=0, duplicates=0, outside=0, last_write=-1;
    integer missing=0, wrong=0, ok=0, early=0, extra=0, busy_attempts=0;
    bit seen[0:4095];
    bit monitor_act=0, weight_error=0;
    task automatic enqueue(input int base, input int words);
        for (int j=0;j<words;j++) begin
            queue_addr[queued]=base+j;
            queued++;
        end
    endtask

    // Sample the actual TDP port at the write edge, before nonblocking updates.
    always @(posedge clk) if (monitor_act) begin : check_port
        integer a, lane, expected_addr;
        logic [31:0] payload;
        cycle++;
        if (cycle>1100) $fatal(1,"watchdog");
        if (^ready === 1'bx || ^`ACT.b_we === 1'bx || ^dut.head_start_pulse === 1'bx)
            $fatal(1,"unknown control");
        if (|(offer & ~ready)) stalls++;
        if (fire!=0 && fire!=1 && fire!=2 && fire!=4) $fatal(1,"multiple grants");
        if ((n3==16 && ready[0]) || (n4==4 && ready[1]) || (n5==1 && ready[2]))
            $fatal(1,"completed input reopened before Head completion");
        if (dut.head_start_pulse) begin
            starts++;
            $display("START cycle=%0d last_write=%0d writes=%0d input=%0d/%0d/%0d fire=%b",
                     cycle,last_write,writes,n3,n4,n5,fire);
            if (cycle<=last_write || writes!=704 || n3!=16 || n4!=4 || n5!=1 || bad_addr || bad_data || duplicates)
                early++;
            if (fire!=0) extra++;
        end
        if (fire[0]) begin enqueue(n3*32,32); n3++; end
        if (fire[1]) begin enqueue(512+n4*32,32); n4++; end
        if (fire[2]) begin enqueue(640+n5*64,64); n5++; end
        if (busy && (fire!=0 || |ready)) $fatal(1,"grant during busy");
        if (busy && dut.bridge_we) busy_attempts++;
        if (!busy && dut.bridge_we) begin
            if (intents>=queued) $fatal(1,"unexpected bridge word");
            expected_addr=queue_addr[intents];
            intents++;
            if (`ACT.b_we==0) begin
                if (dropped<2 || expected_addr>=640)
                    $display("LOST expected=%0d generated=%0d active=%b",expected_addr,dut.bridge_waddr,dut.bridge_active);
                dropped++;
            end
        end
        if (!busy && |`ACT.b_we) begin
            if (!dut.bridge_we) $fatal(1,"unexpected RAM write");
            case (`ACT.b_we)
                16'h000f: lane=0;
                16'h00f0: lane=1;
                16'h0f00: lane=2;
                16'hf000: lane=3;
                default: $fatal(1,"invalid byte mask");
            endcase
            a=4*`ACT.b_addr+lane;
            payload=`ACT.b_din[32*lane+:32];
            if (^a===1'bx || a>=4096) $fatal(1,"invalid address");
            if (a!=expected_addr) begin
                if (!bad_addr) $display("FIRST_ADDR expected=%0d actual=%0d data=%h",expected_addr,a,payload);
                bad_addr++;
            end
            if (payload !== tag(expected_addr)) bad_data++;
            if (seen[a]) duplicates++;
            if (a>=704) outside++;
            seen[a]=1;
            writes++;
            last_write=cycle;
            if ($test$plusargs("trace"))
                $display("WRITE %0d %0d %0d %h %h",cycle,expected_addr,a,payload,`ACT.b_we);
        end
    end

    task automatic weight(input integer row, input logic [31:0] value);
        host=1; ha=row*4; hd=value;
        @(posedge clk);
        $display("WGT requested=%0d actual=%0d",row,`WGT.b_addr);
        @(negedge clk);
        if (`WGT.mem[row][31:0] !== value) weight_error=1;
    endtask

    task automatic run_frame;
        n3=0; n4=0; n5=0; cycle=0; stalls=0; starts=0;
        queued=0; intents=0; writes=0; dropped=0; last_write=-1;
        missing=0; wrong=0; ok=0; busy_attempts=0;
        bad_addr=0; bad_data=0; duplicates=0; outside=0; early=0; extra=0;
        foreach (seen[j]) seen[j]=0;
        monitor_act=1;
        // Once offered, a pixel stays stable until its own handshake.
        // 0 serial, 1 concurrent, 2 interleaved, 3 P5 first, 4 next frame pending,
        // 5 P4 burst halfway through P3. All modes use one complete frame as oracle.
        // 6 medium first, 7 large between small and medium.
        if (mode<0 || mode>7) $fatal(1,"invalid mode");
        while (starts==0 && cycle<820) begin
            s=pixel(n3*32); m=pixel(512+n4*32); l=pixel(640+n5*64);
            if (mode==1) offer={n5<1,n4<4,n3<16};
            else if (mode==6 && n4<4) offer=2;
            else if (mode==7 && n3==16 && n5==0) offer=4;
            else if (mode==3 && n5==0) offer=4;
            else if (mode==5 && n3==8 && n4<4) offer=2;
            else if (mode==2 && n4<4 && n3>=4*(n4+1)) offer=2;
            else if (n3<16) offer=1;
            else if (n4<4) offer=2;
            else if (n5<1) offer=4;
            else if (mode==4 && !second_frame) begin
                // Present next frame's first pixel before the last P5 write.
                s=pixel(0) ^ {256{16'hff00}};
                offer=1;
            end
            else offer=0;
            @(negedge clk);
        end
        if (!starts || busy!==1'b1) $fatal(1,"missing start or busy");
        while (busy) @(negedge clk);
        if (dut.head_done!==1'b1) $fatal(1,"missing done");
        $display("DONE frame=%0d cycle=%0d",second_frame,cycle);
        @(negedge clk);
        if (dut.head_done || !ready[0]) $fatal(1,"bridge did not rearm");
        monitor_act=0;
        $display("busy_attempts=%0d",busy_attempts);
        for (int j=0;j<704;j++) begin
            if (!seen[j]) missing++;
            else if (`ACT.mem[j/4][32*(j%4)+:32] !== tag(j)) wrong++;
            else ok++;
        end
        $display("mode=%0d local=%b input=%0d/%0d/%0d stalls=%0d intents=%0d writes=%0d lost=%0d",
                 mode,LOCAL_BASE,n3,n4,n5,stalls,intents,writes,dropped);
        $display("addr_err=%0d data_err=%0d duplicates=%0d outside=%0d ok=%0d missing=%0d wrong=%0d starts=%0d early=%0d extra=%0d",
                 bad_addr,bad_data,duplicates,outside,ok,missing,wrong,starts,early,extra);
        if (ok!=704 || writes!=704 || intents!=704 || dropped || busy_attempts || outside || duplicates || bad_addr || bad_data || starts!=1 || early || extra || weight_error)
            $fatal(1,"FAIL bridge contract");
    endtask

    initial begin
        if (!$value$plusargs("mode=%d",mode)) mode=0;
        force dut.head_small_valid=offer[0];
        force dut.head_medium_valid=offer[1];
        force dut.head_large_valid=offer[2];
        force dut.head_small_data=s[2047:0];
        force dut.head_medium_data=m[2047:0];
        force dut.head_large_data=l;
        repeat(3) @(negedge clk);
        rst_n=1;
        weight(0,32'h11223344);
        weight(16383,32'h55667788);
        weight(16384,32'h99aabbcc);
        weight(18759,32'hdeadbeef);
        host=0;
        if (`WGT.mem[0][31:0] !== 32'h11223344) weight_error=1;
        $display("WAW=%0d alias=%b row0=%h",WAW,weight_error,`WGT.mem[0][31:0]);
        // Zero convolution layers and three 1x1 grids: exercise the real Head
        // control path through done without a checkpoint or a forced busy signal.
        dut.u_head_core.u_prog.mem[0]=0;
        dut.u_head_core.u_prog.mem[1]=1;
        dut.u_head_core.u_prog.mem[2]=5;
        dut.u_head_core.u_prog.mem[3]=16;
        for (int scale=0;scale<3;scale++) begin
            dut.u_head_core.u_prog.mem[4+6*scale]=scale;
            dut.u_head_core.u_prog.mem[5+6*scale]=4*scale;
            dut.u_head_core.u_prog.mem[6+6*scale]=1;
            dut.u_head_core.u_prog.mem[7+6*scale]=1;
            dut.u_head_core.u_prog.mem[8+6*scale]=3+scale;
            dut.u_head_core.u_prog.mem[9+6*scale]=1;
        end
        if (mode==7) begin
            // Abort after completing P5 and partially serializing P3.
            l=pixel(640); offer=4;
            @(negedge clk);
            s=pixel(0); offer=1;
            repeat (72) @(negedge clk);
            if (dut.bridge_we!==1'b1 || ready[2]!==0) $fatal(1,"reset setup");
            rst_n=0; offer=0;
            repeat (2) @(negedge clk);
            if ({ready,busy,dut.head_start_pulse,`ACT.b_we} !== '0) $fatal(1,"reset leak");
            rst_n=1;
            $display("RESET mid-write");
        end
        run_frame();
        if (mode==4) begin
            second_frame=1;
            run_frame();
        end
        $display("PASS bridge contract");
        $finish;
    end
    `undef ACT
    `undef WGT
endmodule
