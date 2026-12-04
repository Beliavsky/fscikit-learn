! Namespaced free-form adaptation; see ../PROVENANCE.json and retained licenses.
!-----------------------------------------------------------------------
!\BeginDoc
!
!\Name: fsk_arpack_dsgets
!
!\Description:
!  Given the eigenvalues of the symmetric tridiagonal matrix H,
!  computes the NP shifts AMU that are zeros of the polynomial of
!  degree NP which filters out components of the unwanted eigenvectors
!  corresponding to the AMU's based on some given criteria.
!
!  NOTE: This is called even in the case of user specified shifts in
!  order to sort the eigenvalues, and error bounds of H for later use.
!
!\Usage:
!  call fsk_arpack_dsgets
!     ( ISHIFT, WHICH, KEV, NP, RITZ, BOUNDS, SHIFTS )
!
!\Arguments
!  ISHIFT  Integer.  (INPUT)
!          Method for selecting the implicit shifts at each iteration.
!          ISHIFT = 0: user specified shifts
!          ISHIFT = 1: exact shift with respect to the matrix H.
!
!  WHICH   Character*2.  (INPUT)
!          Shift selection criteria.
!          'LM' -> KEV eigenvalues of largest magnitude are retained.
!          'SM' -> KEV eigenvalues of smallest magnitude are retained.
!          'LA' -> KEV eigenvalues of largest value are retained.
!          'SA' -> KEV eigenvalues of smallest value are retained.
!          'BE' -> KEV eigenvalues, half from each end of the spectrum.
!                  If KEV is odd, compute one more from the high end.
!
!  KEV      Integer.  (INPUT)
!          KEV+NP is the size of the matrix H.
!
!  NP      Integer.  (INPUT)
!          Number of implicit shifts to be computed.
!
!  RITZ    Double precision array of length KEV+NP.  (INPUT/OUTPUT)
!          On INPUT, RITZ contains the eigenvalues of H.
!          On OUTPUT, RITZ are sorted so that the unwanted eigenvalues
!          are in the first NP locations and the wanted part is in
!          the last KEV locations.  When exact shifts are selected, the
!          unwanted part corresponds to the shifts to be applied.
!
!  BOUNDS  Double precision array of length KEV+NP.  (INPUT/OUTPUT)
!          Error bounds corresponding to the ordering in RITZ.
!
!  SHIFTS  Double precision array of length NP.  (INPUT/OUTPUT)
!          On INPUT:  contains the user specified shifts if ISHIFT = 0.
!          On OUTPUT: contains the shifts sorted into decreasing order
!          of magnitude with respect to the Ritz estimates contained in
!          BOUNDS. If ISHIFT = 0, SHIFTS is not modified on exit.
!
!\EndDoc
!
!-----------------------------------------------------------------------
!
!\BeginLib
!
!\Local variables:
!     xxxxxx  real
!
!\Routines called:
!     fsk_arpack_dsortr  ARPACK utility sorting routine.
!     fsk_arpack_ivout   ARPACK utility routine that prints integers.
!     fsk_arpack_arscnd  ARPACK utility routine for fsk_arpack_timing.
!     fsk_arpack_dvout   ARPACK utility routine that prints vectors.
!     fsk_arpack_dcopy   Level 1 BLAS that copies one vector to another.
!     fsk_arpack_dswap   Level 1 BLAS that swaps the contents of two vectors.
!
!\Author
!     Danny Sorensen               Phuong Vu
!     Richard Lehoucq              CRPC / Rice University
!     Dept. of Computational &     Houston, Texas
!     Applied Mathematics
!     Rice University
!     Houston, Texas
!
!\Revision history:
!     xx/xx/93: Version ' 2.1'
!
!\SCCS Information: @(#)
! FILE: sgets.F   SID: 2.4   DATE OF SID: 4/19/96   RELEASE: 2
!
!\Remarks
!
!\EndLib
!
!-----------------------------------------------------------------------
!
subroutine fsk_arpack_dsgets ( ishift, which, kev, np, ritz, bounds, shifts )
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
character*2 which
integer    ishift, kev, np
!
!     %-----------------%
!     | Array Arguments |
!     %-----------------%
!
Double precision &
  & bounds(kev+np), ritz(kev+np), shifts(np)
!
!     %------------%
!     | Parameters |
!     %------------%
!
Double precision &
  & one, zero
parameter (one = 1.0D+0, zero = 0.0D+0)
!
!     %---------------%
!     | Local Scalars |
!     %---------------%
!
integer    kevd2, msglvl
!
!     %----------------------%
!     | External Subroutines |
!     %----------------------%
!
external   fsk_arpack_dswap, fsk_arpack_dcopy, fsk_arpack_dsortr, fsk_arpack_arscnd
!
!     %---------------------%
!     | Intrinsic Functions |
!     %---------------------%
!
intrinsic    max, min
!
!     %-----------------------%
!     | Executable Statements |
!     %-----------------------%
!
!     %-------------------------------%
!     | Initialize fsk_arpack_timing statistics  |
!     | & message level for debugging |
!     %-------------------------------%
!
call fsk_arpack_arscnd (t0)
msglvl = msgets
!
if (which .eq. 'BE') then
!
!        %-----------------------------------------------------%
!        | Both ends of the spectrum are requested.            |
!        | Sort the eigenvalues into algebraically increasing  |
!        | order first then swap high end of the spectrum next |
!        | to low end in appropriate locations.                |
!        | NOTE: when np < floor(kev/2) be careful not to swap |
!        | overlapping locations.                              |
!        %-----------------------------------------------------%
!
call fsk_arpack_dsortr ('LA', .true., kev+np, ritz, bounds)
kevd2 = kev / 2
if ( kev .gt. 1 ) then
call fsk_arpack_dswap ( min(kevd2,np), ritz, 1, &
  & ritz( max(kevd2,np)+1 ), 1)
call fsk_arpack_dswap ( min(kevd2,np), bounds, 1, &
  & bounds( max(kevd2,np)+1 ), 1)
end if
!
else
!
!        %----------------------------------------------------%
!        | LM, SM, LA, SA case.                               |
!        | Sort the eigenvalues of H into the desired order   |
!        | and apply the resulting order to BOUNDS.           |
!        | The eigenvalues are sorted so that the wanted part |
!        | are always in the last KEV locations.               |
!        %----------------------------------------------------%
!
call fsk_arpack_dsortr (which, .true., kev+np, ritz, bounds)
end if
!
if (ishift .eq. 1 .and. np .gt. 0) then
!
!        %-------------------------------------------------------%
!        | Sort the unwanted Ritz values used as shifts so that  |
!        | the ones with largest Ritz estimates are first.       |
!        | This will tend to minimize the effects of the         |
!        | forward instability of the iteration when the shifts  |
!        | are applied in subroutine fsk_arpack_dsapps.                     |
!        %-------------------------------------------------------%
!
call fsk_arpack_dsortr ('SM', .true., np, bounds, ritz)
call fsk_arpack_dcopy (np, ritz, 1, shifts, 1)
end if
!
call fsk_arpack_arscnd (t1)
tsgets = tsgets + (t1 - t0)
!
if (msglvl .gt. 0) then
call fsk_arpack_ivout (logfil, 1, [kev], ndigit, '_sgets: KEV is')
call fsk_arpack_ivout (logfil, 1, [np], ndigit, '_sgets: NP is')
call fsk_arpack_dvout (logfil, kev+np, ritz, ndigit, &
  & '_sgets: Eigenvalues of current H matrix')
call fsk_arpack_dvout (logfil, kev+np, bounds, ndigit, &
  & '_sgets: Associated Ritz estimates')
end if
!
return
!
!     %---------------%
!     | End of fsk_arpack_dsgets |
!     %---------------%
!
end
