%% Numeric UR5 Jacobian at PICK configuration
clear; clc;

%% Joint configuration for PICK pose (approximate IK solution)
th1 = 0.418;
th2 = -0.785;
th3 = 1.846;
th4 = -2.630;
th5 = 1.571;
th6 = 0.418;

q = [th1 th2 th3 th4 th5 th6];

%% UR5 Standard DH Parameters (from UR documentation)
a     = [0      -0.425   -0.39225    0        0       0];
d     = [0.089159 0        0        0.10915  0.09465  0.0823];
alpha = [pi/2     0        0        pi/2    -pi/2     0];

%% DH Transform Function
dh = @(a,d,alpha,theta) [ ...
    cos(theta), -sin(theta)*cos(alpha),  sin(theta)*sin(alpha), a*cos(theta);
    sin(theta),  cos(theta)*cos(alpha), -cos(theta)*sin(alpha), a*sin(theta);
    0,           sin(alpha),             cos(alpha),            d;
    0,           0,                      0,                     1];

%% Forward Kinematics: T0_i
T = eye(4);
T_all = zeros(4,4,6);
for i = 1:6
    A = dh(a(i), d(i), alpha(i), q(i));
    T = T * A;
    T_all(:,:,i) = T;
end

%% Extract p_i and z_i
p = zeros(3,7);
z = zeros(3,7);

p(:,1) = [0;0;0];
z(:,1) = [0;0;1];

for i = 1:6
    Ti = T_all(:,:,i);
    p(:,i+1) = Ti(1:3,4);
    z(:,i+1) = Ti(1:3,3);
end

p_e = p(:,7);

%% Geometric Jacobian
Jv = zeros(3,6);
Jw = zeros(3,6);

for i = 1:6
    z_prev = z(:,i);
    p_prev = p(:,i);
    Jv(:,i) = cross(z_prev, p_e - p_prev);
    Jw(:,i) = z_prev;
end

J = [Jv; Jw];

disp('Numeric Jacobian J at PICK pose:');
disp(J);