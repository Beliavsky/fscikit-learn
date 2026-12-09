module fsk_svd_la_xisnan
   interface fsk_svd_la_isnan

   module procedure fsk_svd_sisnan
   module procedure fsk_svd_disnan

   end interface

contains

   logical function fsk_svd_sisnan( x )
   use fsk_svd_la_constants, only: wp=>sp
#ifdef USE_IEEE_INTRINSIC
   use, intrinsic :: ieee_arithmetic
#elif USE_ISNAN
   intrinsic :: isnan
#endif
   real(wp) :: x
#ifdef USE_IEEE_INTRINSIC
   fsk_svd_sisnan = ieee_is_nan(x)
#elif USE_ISNAN
   fsk_svd_sisnan = isnan(x)
#else
   fsk_svd_sisnan = fsk_svd_slaisnan(x,x)

   contains
   logical function fsk_svd_slaisnan( x, y )
   use fsk_svd_la_constants, only: wp=>sp
   real(wp) :: x, y
   fsk_svd_slaisnan = ( x.ne.y )
   end function fsk_svd_slaisnan
#endif
   end function fsk_svd_sisnan

   logical function fsk_svd_disnan( x )
   use fsk_svd_la_constants, only: wp=>dp
#ifdef USE_IEEE_INTRINSIC
   use, intrinsic :: ieee_arithmetic
#elif USE_ISNAN
   intrinsic :: isnan
#endif
   real(wp) :: x
#ifdef USE_IEEE_INTRINSIC
   fsk_svd_disnan = ieee_is_nan(x)
#elif USE_ISNAN
   fsk_svd_disnan = isnan(x)
#else
   fsk_svd_disnan = fsk_svd_dlaisnan(x,x)

   contains
   logical function fsk_svd_dlaisnan( x, y )
   use fsk_svd_la_constants, only: wp=>dp
   real(wp) :: x, y
   fsk_svd_dlaisnan = ( x.ne.y )
   end function fsk_svd_dlaisnan
#endif
   end function fsk_svd_disnan

end module fsk_svd_la_xisnan
