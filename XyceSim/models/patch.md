@@ -40,6 +40,7 @@
   output w_position;// w-width pin
  
   electrical p, n,gnd;
+  electrical x_node; // <----- To hold internal state for the ddt() integration 
   Distance w_position;
   ground gnd;
@@ -578,10 +579,15 @@
     end
 
 
+    // Compute the effective derivative by applying windowing.
+    // Right now, assuming no window only as requested or generally.
 // No window
     if (window_type==0) begin 
      
-    x=x_last+dt*dxdt;   
+    // Native ddt() operator integration via electrical node equation
+    // C*dv/dt = I  => 1F * ddt(V) = dxdt
+    // Add a tiny generic resistor to pin DC initialization to init_state*D
+    I(x_node, gnd) <+ ddt(1.0 * V(x_node, gnd)) - dxdt + 1e-12 * (V(x_node, gnd) - init_state*D);
+    x = V(x_node, gnd);
         
     end // No window
