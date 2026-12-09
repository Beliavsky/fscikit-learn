!> \brief \b DLAPY2 returns sqrt(x2+y2).
!
!  =========== DOCUMENTATION ===========
!
! Online html documentation available at
!            http://www.netlib.org/lapack/explore-html/
!
!> \htmlonly
!> Download DLAPY2 + dependencies
!> <a href="http://www.netlib.org/cgi-bin/netlibfiles.tgz?format=tgz&filename=/lapack/lapack_routine/dlapy2.f">
!> [TGZ]</a>
!> <a href="http://www.netlib.org/cgi-bin/netlibfiles.zip?format=zip&filename=/lapack/lapack_routine/dlapy2.f">
!> [ZIP]</a>
!> <a href="http://www.netlib.org/cgi-bin/netlibfiles.txt?format=txt&filename=/lapack/lapack_routine/dlapy2.f">
!> [TXT]</a>
!> \endhtmlonly
!
!  Definition:
!  ===========
!
!       DOUBLE PRECISION FUNCTION DLAPY2( X, Y )
!
!       .. Scalar Arguments ..
!       DOUBLE PRECISION   X, Y
!       ..
!
!
!> \par Purpose:
!  =============
!>
!> \verbatim
!>
!> DLAPY2 returns sqrt(x**2+y**2), taking care not to cause unnecessary
!> overflow and unnecessary underflow.
!> \endverbatim
!
!  Arguments:
!  ==========
!
!> \param[in] X
!> \verbatim
!>          X is DOUBLE PRECISION
!> \endverbatim
!>
!> \param[in] Y
!> \verbatim
!>          Y is DOUBLE PRECISION
!>          X and Y specify the values x and y.
!> \endverbatim
!
!  Authors:
!  ========
!
!> \author Univ. of Tennessee
!> \author Univ. of California Berkeley
!> \author Univ. of Colorado Denver
!> \author NAG Ltd.
!
!> \ingroup lapy2
!
!  =====================================================================
   DOUBLE PRECISION FUNCTION fsk_svd_dlapy2( X, Y )
!
!  -- LAPACK auxiliary routine --
!  -- LAPACK is a software package provided by Univ. of Tennessee,    --
!  -- Univ. of California Berkeley, Univ. of Colorado Denver and NAG Ltd..--
!
!     .. Scalar Arguments ..
   DOUBLE PRECISION   X, Y
!     ..
!
!  =====================================================================
!
!     .. Parameters ..
   DOUBLE PRECISION   ZERO
   PARAMETER          ( ZERO = 0.0D0 )
   DOUBLE PRECISION   ONE
   PARAMETER          ( ONE = 1.0D0 )
!     ..
!     .. Local Scalars ..
   DOUBLE PRECISION   W, XABS, YABS, Z, HUGEVAL
   LOGICAL            X_IS_NAN, Y_IS_NAN
!     ..
!     .. External Functions ..
   LOGICAL            fsk_svd_disnan
   EXTERNAL           fsk_svd_disnan
!     ..
!     .. External Subroutines ..
   DOUBLE PRECISION   fsk_svd_dlamch
!     ..
!     .. Intrinsic Functions ..
   INTRINSIC          ABS, MAX, MIN, SQRT
!     ..
!     .. Executable Statements ..
!
   X_IS_NAN = fsk_svd_disnan( X )
   Y_IS_NAN = fsk_svd_disnan( Y )
   IF ( X_IS_NAN ) fsk_svd_dlapy2 = X
   IF ( Y_IS_NAN ) fsk_svd_dlapy2 = Y
   HUGEVAL = fsk_svd_dlamch( 'Overflow' )
!
   IF ( .NOT.( X_IS_NAN.OR.Y_IS_NAN ) ) THEN
   XABS = ABS( X )
   YABS = ABS( Y )
   W = MAX( XABS, YABS )
   Z = MIN( XABS, YABS )
   IF( Z.EQ.ZERO .OR. W.GT.HUGEVAL ) THEN
   fsk_svd_dlapy2 = W
   ELSE
   fsk_svd_dlapy2 = W*SQRT( ONE+( Z / W )**2 )
   END IF
   END IF
   RETURN
!
!     End of DLAPY2
!
   END
