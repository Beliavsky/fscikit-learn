! Namespaced free-form adaptation; see ../PROVENANCE.json and retained licenses.
!-----------------------------------------------------------------------
!\BeginDoc
!
!\Name: fsk_arpack_dsconv
!
!\Description:
!  Convergence testing for the symmetric Arnoldi eigenvalue routine.
!
!\Usage:
!  call fsk_arpack_dsconv
!     ( N, RITZ, BOUNDS, TOL, NCONV )
!
!\Arguments
!  N       Integer.  (INPUT)
!          Number of Ritz values to check for convergence.
!
!  RITZ    Double precision array of length N.  (INPUT)
!          The Ritz values to be checked for convergence.
!
!  BOUNDS  Double precision array of length N.  (INPUT)
!          Ritz estimates associated with the Ritz values in RITZ.
!
!  TOL     Double precision scalar.  (INPUT)
!          Desired relative accuracy for a Ritz value to be considered
!          "converged".
!
!  NCONV   Integer scalar.  (OUTPUT)
!          Number of "converged" Ritz values.
!
!\EndDoc
!
!-----------------------------------------------------------------------
!
!\BeginLib
!
!\Routines called:
!     fsk_arpack_arscnd  ARPACK utility routine for fsk_arpack_timing.
!     fsk_arpack_dlamch  LAPACK routine that determines machine constants.
!
!\Author
!     Danny Sorensen               Phuong Vu
!     Richard Lehoucq              CRPC / Rice University
!     Dept. of Computational &     Houston, Texas
!     Applied Mathematics
!     Rice University
!     Houston, Texas
!
!\SCCS Information: @(#)
! FILE: sconv.F   SID: 2.4   DATE OF SID: 4/19/96   RELEASE: 2
!
!\Remarks
!     1. Starting with version 2.4, this routine no longer uses the
!        Parlett strategy using the gap conditions.
!
!\EndLib
!
!-----------------------------------------------------------------------
!
subroutine fsk_arpack_dsconv (n, ritz, bounds, tol, nconv)
!
!     %----------------------------------------------------%
!     | Include files for debugging and fsk_arpack_timing information |
!     %----------------------------------------------------%
!
!
!\SCCS Information: @(#) 
! FILE: fsk_arpack_debug.h   SID: 2.3   DATE OF SID: 11/16/95   RELEASE: 2 
!
!     %---------------------------------%
!     | See fsk_arpack_debug.doc for documentation |
!     %---------------------------------%
integer  logfil, ndigit, mgetv0, &
  & msaupd, msaup2, msaitr, mseigt, msapps, msgets, mseupd, &
  & mnaupd, mnaup2, mnaitr, mneigh, mnapps, mngets, mneupd, &
  & mcaupd, mcaup2, mcaitr, mceigh, mcapps, mcgets, mceupd
common /fsk_arpack_debug/ &
  & logfil, ndigit, mgetv0, &
  & msaupd, msaup2, msaitr, mseigt, msapps, msgets, mseupd, &
  & mnaupd, mnaup2, mnaitr, mneigh, mnapps, mngets, mneupd, &
  & mcaupd, mcaup2, mcaitr, mceigh, mcapps, mcgets, mceupd
!     %--------------------------------%
!     | See stat.doc for documentation |
!     %--------------------------------%
!
!\SCCS Information: @(#) 
! FILE: stat.h   SID: 2.2   DATE OF SID: 11/16/95   RELEASE: 2 
!
real       t0, t1, t2, t3, t4, t5
save       t0, t1, t2, t3, t4, t5
!
integer    nopx, nbx, nrorth, nitref, nrstrt
real       tsaupd, tsaup2, tsaitr, tseigt, tsgets, tsapps, tsconv, &
  & tnaupd, tnaup2, tnaitr, tneigh, tngets, tnapps, tnconv, &
  & tcaupd, tcaup2, tcaitr, tceigh, tcgets, tcapps, tcconv, &
  & tmvopx, tmvbx, tgetv0, titref, trvec
common /fsk_arpack_timing/ &
  & nopx, nbx, nrorth, nitref, nrstrt, &
  & tsaupd, tsaup2, tsaitr, tseigt, tsgets, tsapps, tsconv, &
  & tnaupd, tnaup2, tnaitr, tneigh, tngets, tnapps, tnconv, &
  & tcaupd, tcaup2, tcaitr, tceigh, tcgets, tcapps, tcconv, &
  & tmvopx, tmvbx, tgetv0, titref, trvec
!
!     %------------------%
!     | Scalar Arguments |
!     %------------------%
!
integer    n, nconv
Double precision &
  & tol
!
!     %-----------------%
!     | Array Arguments |
!     %-----------------%
!
Double precision &
  & ritz(n), bounds(n)
!
!     %---------------%
!     | Local Scalars |
!     %---------------%
!
integer    i
Double precision &
  & temp, eps23
!
!     %-------------------%
!     | External routines |
!     %-------------------%
!
Double precision &
  & fsk_arpack_dlamch
external   fsk_arpack_dlamch

!     %---------------------%
!     | Intrinsic Functions |
!     %---------------------%
!
intrinsic    abs
!
!     %-----------------------%
!     | Executable Statements |
!     %-----------------------%
!
call fsk_arpack_arscnd (t0)
!
eps23 = fsk_arpack_dlamch('Epsilon-Machine')
eps23 = eps23**(2.0D+0 / 3.0D+0)
!
nconv  = 0
do 10 i = 1, n
!
!        %-----------------------------------------------------%
!        | The i-th Ritz value is considered "converged"       |
!        | when: bounds(i) .le. TOL*max(eps23, abs(ritz(i)))   |
!        %-----------------------------------------------------%
!
temp = max( eps23, abs(ritz(i)) )
if ( bounds(i) .le. tol*temp ) then
nconv = nconv + 1
end if
!
10 continue
!
call fsk_arpack_arscnd (t1)
tsconv = tsconv + (t1 - t0)
!
return
!
!     %---------------%
!     | End of fsk_arpack_dsconv |
!     %---------------%
!
end
