NAME          SYN03MILP
ROWS
 N  OBJ
 G  DEM
 L  CAP1
 L  CAP2
 L  LINK
COLUMNS
    X1        OBJ                  1.5
    X1        DEM                  1.0
    X1        CAP1                 1.0
    X2        OBJ                  2.0
    X2        DEM                  1.0
    X2        CAP2                 1.0
    MARK0000  'MARKER'                 'INTORG'
    Y1        OBJ                 10.0
    Y1        CAP1                -6.0
    Y1        LINK                -2.0
    Y2        OBJ                 12.0
    Y2        CAP2                -6.0
    Y2        LINK                -2.0
    Z1        OBJ                  3.0
    Z1        DEM                  2.0
    Z1        LINK                 1.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    RHS1      DEM                  9.0
    RHS1      CAP1                 0.0
    RHS1      CAP2                 0.0
    RHS1      LINK                 0.0
BOUNDS
 UP BND1      X1                  10.0
 UP BND1      X2                  10.0
 BV BND1      Y1
 BV BND1      Y2
 LI BND1      Z1                   0.0
 UI BND1      Z1                   4.0
ENDATA
