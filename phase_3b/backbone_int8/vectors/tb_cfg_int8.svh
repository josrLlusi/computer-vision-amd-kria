// Dibangkitkan otomatis oleh scripts/int8/ekstrak_uji_int8.py - JANGAN diedit
// TB8_MODE: 0 = conv_kxk_int8, 1 = c3k2_int8, 2 = backbone_l0_l5_int8
localparam int TB8_MODE  = 2;
localparam int TB8_IN_W  = 160;
localparam int TB8_IN_H  = 160;
localparam int TB8_IN_CH = 3;
localparam int TB8_OUT_W = 20;
localparam int TB8_OUT_H = 20;
localparam int TB8_OUT_CH= 128;
localparam int TB8_O2_W  = 10;
localparam int TB8_O2_H  = 10;
localparam int TB8_O2_CH = 128;
localparam int TB8_K     = 1;
localparam int TB8_S     = 1;
localparam int TB8_PIC   = 1;
localparam int TB8_POC   = 1;
localparam int TB8_C     = 1;
localparam int TB8_CB    = 1;
localparam int TB8_P1I   = 1;
localparam int TB8_P1O   = 1;
localparam int TB8_PM1I  = 1;
localparam int TB8_PM1O  = 1;
localparam int TB8_PM2I  = 1;
localparam int TB8_PM2O  = 1;
localparam int TB8_P2I   = 1;
localparam int TB8_P2O   = 1;
localparam TB8_PREFIX = "L2i8";
