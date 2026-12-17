! /*********************************************************************/
! /* Copyright 2009, 2010 The University of Texas at Austin.           */
! /* All rights reserved.                                              */
! /*                                                                   */
! /* Redistribution and use in source and binary forms, with or        */
! /* without modification, are permitted provided that the following   */
! /* conditions are met:                                               */
! /*                                                                   */
! /*   1. Redistributions of source code must retain the above         */
! /*      copyright notice, this list of conditions and the following  */
! /*      disclaimer.                                                  */
! /*                                                                   */
! /*   2. Redistributions in binary form must reproduce the above      */
! /*      copyright notice, this list of conditions and the following  */
! /*      disclaimer in the documentation and/or other materials       */
! /*      provided with the distribution.                              */
! /*                                                                   */
! /*    THIS  SOFTWARE IS PROVIDED  BY THE  UNIVERSITY OF  TEXAS AT    */
! /*    AUSTIN  ``AS IS''  AND ANY  EXPRESS OR  IMPLIED WARRANTIES,    */
! /*    INCLUDING, BUT  NOT LIMITED  TO, THE IMPLIED  WARRANTIES OF    */
! /*    MERCHANTABILITY  AND FITNESS FOR  A PARTICULAR  PURPOSE ARE    */
! /*    DISCLAIMED.  IN  NO EVENT SHALL THE UNIVERSITY  OF TEXAS AT    */
! /*    AUSTIN OR CONTRIBUTORS BE  LIABLE FOR ANY DIRECT, INDIRECT,    */
! /*    INCIDENTAL,  SPECIAL, EXEMPLARY,  OR  CONSEQUENTIAL DAMAGES    */
! /*    (INCLUDING, BUT  NOT LIMITED TO,  PROCUREMENT OF SUBSTITUTE    */
! /*    GOODS  OR  SERVICES; LOSS  OF  USE,  DATA,  OR PROFITS;  OR    */
! /*    BUSINESS INTERRUPTION) HOWEVER CAUSED  AND ON ANY THEORY OF    */
! /*    LIABILITY, WHETHER  IN CONTRACT, STRICT  LIABILITY, OR TORT    */
! /*    (INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY WAY OUT    */
! /*    OF  THE  USE OF  THIS  SOFTWARE,  EVEN  IF ADVISED  OF  THE    */
! /*    POSSIBILITY OF SUCH DAMAGE.                                    */
! /*                                                                   */
! /* The views and conclusions contained in the software and           */
! /* documentation are those of the authors and should not be          */
! /* interpreted as representing official policies, either expressed   */
! /* or implied, of The University of Texas at Austin.                 */
! /*********************************************************************/
! Fortran transcription of OpenBLAS 0.3.28 x86-64 NRM2 x87 accumulation with pinned Windows 53-bit precision.
! Full retained upstream BSD conditions are above and in OPENBLAS-NRM2-LICENSE.
function fsk_svd_theil_dnrm2(n,x,incx)result(value)
 use,intrinsic::iso_fortran_env,only:real64
 implicit none
 integer,parameter::requested=selected_real_kind(33,300),extended=merge(requested,real64,requested>0)
 integer,intent(in)::n,incx
 real(real64),intent(in)::x(*)
 real(real64)::value
 real(extended)::sums(4),item,total
 interface
 function fsk_svd_dnrm2(n,x,incx)result(value)
 import real64
 integer::n,incx
 real(real64)::x(*),value
 end function
 end interface
 integer::i,j,lane,finish,position
 value=0
 if(n<=0.or.incx<=0)return
 if(requested<0)then
  value=fsk_svd_dnrm2(n,x,incx);return
 end if
 sums=0;finish=n-mod(n,8);position=1
 do i=1,finish,8
  do j=0,7
   lane=mod(j,4)+1;item=real(x(position),extended)
   sums(lane)=round53(sums(lane)+round53(item*item));position=position+incx
  end do
 end do
 do i=finish+1,n
  item=real(x(position),extended);sums(1)=round53(sums(1)+round53(item*item));position=position+incx
 end do
 total=round53(round53(round53(sums(3)+sums(1))+sums(2))+sums(4))
 value=real(round53(sqrt(total)),real64)
contains
 function round53(input)result(output)
  real(extended),intent(in)::input
  real(extended)::output
  integer::power
  ! A quad intermediate retains the exact product of two binary64 inputs.
  ! Round the significand to binary64 while retaining the wide exponent.
  output=input
  if(input==0)return
  power=exponent(input)
  output=scale(real(real(fraction(input),real64),extended),power)
 end function
end function
