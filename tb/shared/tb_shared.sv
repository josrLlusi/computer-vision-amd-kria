`timescale 1ns/1ps
module tb_shared;
    bit clk=0, rst_n=0, cfg_valid=0, done_ready=0;
    always #5 clk=~clk;
    wire cfg_ready,done_valid,req_valid,req_write,rsp_ready;
    wire [2:0] error;
    wire [31:0] req_addr;
    wire [63:0] req_data;
    logic [8:0] cfg_h,cfg_w;
    logic [9:0] cfg_cin,cfg_cout;
    logic cfg_k3,cfg_stride2,cfg_dw;
    logic [7:0] cfg_zero;
    logic [31:0] cfg_input,cfg_weights,cfg_params,cfg_lut,cfg_output;

    logic [63:0] mem [0:'h3201f];
    logic [63:0] expected [0:32767];
    logic [39:0] taps [0:131071];
    bit seen [0:32767];
    integer id,h,w,ci,co,k,s,dw,zi,chain,stalls,nread,nwrite,ideal;
    integer oh,ow,ciw,cow,src,dst,nwgt;
    string name;
    bit checking=0,hold_bus=0,fail_read=0,fail_write=0;
    bit pending=0,blocked=0;
    reg [31:0] randstate=32'hc0013505;
    reg [1:0] delay_left;
    reg [96:0] saved;
    logic [63:0] rsp_data;
    logic rsp_error;
    wire req_ready = !pending && !hold_bus && (!stalls || randstate[1:0]!=0);
    wire rsp_valid = pending && delay_left==0;
    shared_conv dut(.*);

    integer ticks=0,reads,writes,accs,pres,rs,ws,waits,started,cycles;
    integer addr,index,position;
    always @(posedge clk) begin
        ticks = ticks+1;
        if (ticks>20000000) $fatal(1,"Global watchdog");
        randstate <= {randstate[30:0],randstate[31]^randstate[21]^randstate[1]^randstate[0]};
        if (!rst_n) begin
            pending <= 0;
            blocked <= 0;
            if (req_valid || rsp_ready || cfg_ready || done_valid) $fatal(1,"Reset handshake");
        end else begin
            if (blocked && (!req_valid || saved!=={req_write,req_addr,req_data}))
                $fatal(1,"Request changed during stall");
            blocked <= req_valid && !req_ready;
            saved <= {req_write,req_addr,req_data};
            if (pending && delay_left!=0) delay_left <= delay_left-1'b1;
            if (rsp_valid && rsp_ready) pending <= 0;
            if (pending && req_valid) $fatal(1,"Multiple outstanding requests");
            if (req_valid && req_ready) begin
                if ($isunknown({req_addr,req_write}) || req_addr[2:0]!=0) $fatal(1,"Bad address");
                pending <= 1;
                delay_left <= stalls ? randstate[5:4] : 0;
                rsp_error <= req_write ? fail_write : fail_read;
                addr = req_addr>>3;
                if (req_write) begin
                    if (!fail_write) mem[addr] <= req_data;
                    if (checking) begin
                        index = addr-dst;
                        if (index<0 || index>=nwrite || seen[index]) $fatal(1,"Bad/duplicate output");
                        if (req_data!==expected[index])
                            $fatal(1,"%s word %0d got %h expected %h",name,index,req_data,expected[index]);
                        seen[index]=1;
                        writes=writes+1;
                    end
                end else begin
                    rsp_data <= mem[addr];
                    if (checking) begin
                        if (!((addr>=src && addr<src+h*w*ciw) ||
                              (addr>='h20000 && addr<'h20000+nwgt) ||
                              (addr>='h30000 && addr<'h30000+cow*8) ||
                              (addr>='h32000 && addr<'h32020))) $fatal(1,"Read outside descriptor");
                        reads=reads+1;
                    end
                end
            end
            if (checking) begin
                if (req_valid && !req_ready) begin
                    if (req_write) ws=ws+1;
                    else rs=rs+1;
                end
                if (rsp_ready && !rsp_valid) waits=waits+1;
                // White-box checks localize errors hidden by saturation or a LUT.
                if (dut.state==dut.MULT || dut.state==dut.PACK) begin
                    position = ((dut.cy/s)*ow+dut.cx/s)*co+dut.group_id*8+dut.lane;
                    if (position<0 || position>=oh*ow*co) $fatal(1,"Bad tap position");
                    if (dut.state==dut.MULT) begin
                        if (dut.acc!==taps[position][39:8])
                            $fatal(1,"%s accumulator %0d got %h expected %h",name,position,dut.acc,taps[position][39:8]);
                        accs=accs+1;
                    end else begin
                        if (dut.pre!==taps[position][7:0]) $fatal(1,"Pre mismatch %s %0d",name,position);
                        pres=pres+1;
                    end
                end
            end
        end
    end

    task automatic reset_bus;
        begin
            rst_n=0; cfg_valid=0; done_ready=0; hold_bus=0;
            repeat (3) @(negedge clk);
            rst_n=1;
            @(negedge clk);
            if (!cfg_ready || done_valid || req_valid || pending) $fatal(1,"Bad reset recovery");
        end
    endtask

    task automatic launch;
        begin
            if (!cfg_ready) $fatal(1,"Engine failed to become ready");
            cfg_h=h; cfg_w=w; cfg_cin=ci; cfg_cout=co;
            cfg_k3=k==3; cfg_stride2=s==2; cfg_dw=dw; cfg_zero=zi;
            cfg_input=src*8; cfg_output=dst*8;
            cfg_weights='h100000; cfg_params='h180000; cfg_lut='h190000;
            cfg_valid=1;
            @(negedge clk);
            started=ticks;
            cfg_valid=0;
            // Poison the live command pins immediately after acceptance.
            cfg_h='x; cfg_w='x; cfg_cin='x; cfg_cout='x; cfg_zero='x;
            cfg_input='x; cfg_output='x; cfg_weights='x; cfg_params='x; cfg_lut='x;
            cfg_dw='x; cfg_k3='x; cfg_stride2='x;
        end
    endtask

    task automatic finish_cmd(input integer status);
        begin
            while (!done_valid) begin
                if (cfg_ready || ticks-started>5000000) $fatal(1,"Busy protocol/watchdog");
                @(negedge clk);
            end
            cycles=ticks-started;
            repeat (4) begin
                if (!done_valid || error!==status[2:0] || cfg_ready || req_valid || pending)
                    $fatal(1,"Completion expected %0d got %0d",status,error);
                @(negedge clk);
            end
            done_ready=1;
            @(negedge clk);
            done_ready=0;
        end
    endtask

    task automatic exceptions;
        reg [63:0] par;
        begin
            launch();
            while (!pending) @(negedge clk);
            reset_bus();
            launch();
            while (dut.state!=dut.DRAIN) @(negedge clk);
            reset_bus();
            launch();
            while (!(req_write && req_valid)) @(negedge clk);
            hold_bus=1;
            repeat(8) @(negedge clk);
            reset_bus();
            h=0; launch(); finish_cmd(1); h=1;
            dw=1; launch(); finish_cmd(1); dw=0;
            fail_read=1; launch(); finish_cmd(2); fail_read=0;
            fail_write=1; launch(); finish_cmd(2); fail_write=0;
            par=mem['h30000];
            mem['h30000][53:48]=0; launch(); finish_cmd(3);
            mem['h30000][53:48]=41; launch(); finish_cmd(3);
            mem['h30000]={par[63:32],32'h7fffffff}; launch(); finish_cmd(4);
            mem['h30000]=par;
            $display("RESET_PASS pending_read pipeline stalled_write");
            $display("FAULT_PASS bad_dims bad_depthwise read_error write_error shift0 shift41 overflow");
        end
    endtask

    integer fd,result,n,j,count;
    initial begin
        fd=$fopen("cases.txt","r");
        result=$fopen("runs.csv","w");
        if (!fd || !result) $fatal(1,"Missing files");
        $fdisplay(result,"id,name,cycles,reads,writes,read_stalls,write_stalls,response_waits,acc_checks,pre_checks,output_bytes,mismatches");
        reset_bus();
        count=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%d %s %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                      id,name,h,w,ci,co,k,s,dw,zi,chain,stalls,nread,nwrite,ideal);
            if (n!=15 || id!=count) $fatal(1,"Bad case descriptor");
            oh=(h+s-1)/s; ow=(w+s-1)/s; ciw=(ci+7)/8; cow=(co+7)/8;
            nwgt=cow*k*k*(dw ? 1 : ciw*8);
            src=chain ? 'h10000 : 'h200;
            dst=chain ? 'h200 : 'h10000;
            $readmemh($sformatf("%0d.mem",id),mem);
            $readmemh($sformatf("%0d.gold",id),expected,0,nwrite-1);
            $readmemh($sformatf("%0d.taps",id),taps,0,oh*ow*co-1);
            if (id==0) exceptions();
            for (j=0;j<nwrite;j=j+1) seen[j]=0;
            reads=0; writes=0; rs=0; ws=0; waits=0; accs=0; pres=0;
            checking=1;
            launch();
            finish_cmd(0);
            checking=0;
            if (reads!=nread || writes!=nwrite || accs!=oh*ow*co || pres!=accs)
                $fatal(1,"Counts %0d %0d %0d %0d",reads,writes,accs,pres);
            if (cycles!=ideal+rs+ws+waits)
                $fatal(1,"Cycle count %0d expected %0d",cycles,ideal+rs+ws+waits);
            $display("CASE_PASS %s cycles=%0d reads=%0d writes=%0d",name,cycles,reads,writes);
            $fdisplay(result,"%0d,%s,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,0",
                      id,name,cycles,reads,writes,rs,ws,waits,accs,pres,accs);
            count=count+1;
        end
        $fclose(fd);
        $fclose(result);
        $display("ALL_PASS %0d cases",count);
        $finish;
    end
endmodule
