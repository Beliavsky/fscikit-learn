! Namespaced free-form adaptation; see ../PROVENANCE.json and retained licenses.
!
!\SCCS Information: @(#)
! FILE: stats.F   SID: 2.1   DATE OF SID: 4/19/96   RELEASE: 2
!     %---------------------------------------------%
!     | Initialize statistic and fsk_arpack_timing information |
!     | for symmetric Arnoldi code.                 |
!     %---------------------------------------------%

subroutine fsk_arpack_dstats

!     %--------------------------------%
!     | See stat.doc for documentation |
!     %--------------------------------%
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

!     %-----------------------%
!     | Executable Statements |
!     %-----------------------%

nopx   = 0
nbx    = 0
nrorth = 0
nitref = 0
nrstrt = 0

tsaupd = 0.0D+0
tsaup2 = 0.0D+0
tsaitr = 0.0D+0
tseigt = 0.0D+0
tsgets = 0.0D+0
tsapps = 0.0D+0
tsconv = 0.0D+0
titref = 0.0D+0
tgetv0 = 0.0D+0
trvec  = 0.0D+0

!     %----------------------------------------------------%
!     | User time including reverse communication overhead |
!     %----------------------------------------------------%
tmvopx = 0.0D+0
tmvbx  = 0.0D+0

return
!
!     End of fsk_arpack_dstats
!
end
