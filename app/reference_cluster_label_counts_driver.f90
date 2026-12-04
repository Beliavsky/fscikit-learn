program reference_cluster_label_counts_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster_information,only:contingency_matrix,contingency_matrix_csr,entropy, &
  pair_confusion_matrix,fowlkes_mallows_score
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 character(2048)::input,output
 integer::u,v,n,m,ka,kb,metric,i,count_
 integer,allocatable::y(:),p(:)
 integer(int64),allocatable::table(:,:)
 real(dp),allocatable::smoothed(:,:)
 class(*),allocatable::a(:),b(:)
 type(csr_matrix)::csr
 real(dp)::value,eps
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;allocate(y(n),p(n));y=[(i,i=1,n)];p=-y
  csr=contingency_matrix_csr(y,p)
  call require(csr%n_rows==n.and.csr%n_cols==n.and.csr%nnz()==n,'million-row CSR contingency size')
  call require(all(csr%data==1).and.all(csr%indices==[(n-i+1,i=1,n)]),'million-row CSR counts/order')
  call require(all(csr%indptr==[(i,i=1,n+1)]),'million-row CSR pointers')
  call require(abs(entropy(y)-log(real(n,dp)))<3.e-12_dp,'million-row entropy')
  print *,'Million-row CSR contingency; eight-terabyte dense matrix avoided: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)metric,n,m,ka,kb,eps;count_=n;if(metric==6)count_=n*m
 allocate(y(count_),p(m));read(u,*)y;read(u,*)p;close(u)
 call typed(y,ka,a);call typed(p,kb,b)
 call ieee_set_flag(ieee_all,.false.)
 if(mod(metric+ka+kb,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 if(metric<5.or.metric==7)then
  if(ka==20)then
   call paired(reshape(y,[n,1]),p)
  else if(ka==21)then
   call paired(y,reshape(p,[m,1]))
  else if(ka==22)then
   call paired(1,p)
  else
   call paired(a(:n),b(:m))
  end if
 else
 select case(metric)
 case(5)
  if(ka==20)then
   value=entropy(reshape(y,[n,1]))
  else if(ka==22)then
   value=entropy(1)
  else
   value=entropy(a(:n))
  end if
 case(6);value=matrix_entropy(a(:count_),n,m)
 end select
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'cluster label counts IEEE state')
 open(newunit=v,file=trim(output),status='replace')
 select case(metric)
 case(0,3)
  write(v,*)'shape',shape(table);write(v,*)'data',table
 case(1)
  write(v,*)'shape',shape(smoothed);write(v,*)'data',smoothed
 case(2,7)
  write(v,*)'shape',csr%n_rows,csr%n_cols;write(v,*)'indptr',csr%indptr
  write(v,*)'indices',csr%indices;write(v,*)'data',csr%data
 case default;write(v,'(es26.17e3)')value
 end select
 close(v)
contains
 subroutine paired(a,b)
  class(*),intent(in)::a(..),b(..)
  select case(metric)
  case(0);table=contingency_matrix(a,b)
  case(1);smoothed=contingency_matrix(a,b,eps=eps)
  case(2);csr=contingency_matrix_csr(a,b)
  case(3);table=pair_confusion_matrix(a,b)
  case(4);value=fowlkes_mallows_score(a,b,sparse=mod(kb,2)==1)
  case(7);csr=contingency_matrix_csr(a,b,eps=eps)
  end select
 end subroutine
 real(dp)function matrix_entropy(a,n,m)result(value)
  class(*),intent(in)::a(:)
  integer,intent(in)::n,m
  select type(a)
  type is(integer);value=entropy(reshape(a,[n,m]))
  type is(integer(int64));value=entropy(reshape(a,[n,m]))
  type is(real(dp));value=entropy(reshape(a,[n,m]))
  type is(real(real32));value=entropy(reshape(a,[n,m]))
  type is(complex(dp));value=entropy(reshape(a,[n,m]))
  type is(complex(real32));value=entropy(reshape(a,[n,m]))
  type is(logical);value=entropy(reshape(a,[n,m]))
  type is(character(*));value=entropy(reshape(a,[n,m]))
  type is(feature_string);value=entropy(reshape(a,[n,m]))
  end select
 end function
 subroutine typed(values,kind_,labels)
  integer,intent(in)::values(:),kind_
  class(*),allocatable,intent(out)::labels(:)
  type(feature_string),allocatable::strings(:)
  character(40),allocatable::chars(:)
  real(dp),allocatable::bad(:)
  complex(dp),allocatable::z(:)
  integer::i
  if(size(values)==0)then
   ! Explicit type allocation avoids GCC's empty polymorphic SOURCE descriptor.
   select case(kind_)
   case(1);allocate(integer(int64)::labels(0))
   case(2,7:9,14);allocate(real(dp)::labels(0))
   case(3,15);allocate(real(real32)::labels(0))
   case(4);allocate(logical::labels(0))
   case(5);allocate(character(40)::labels(0))
   case(6);allocate(feature_string::labels(1))
   case(10:12);allocate(complex(dp)::labels(0))
   case(13,16);allocate(complex(real32)::labels(0))
   case default;allocate(integer::labels(0))
   end select
   return
  end if
  select case(kind_)
  case(1);allocate(labels,source=huge(1_int64)-1000000000_int64+int(values,int64))
  case(2);allocate(labels,source=real(values,dp)*.5_dp+3.25_dp)
  case(3);allocate(labels,source=real(values,real32)*.5_real32)
  case(4);allocate(labels,source=values/=0)
  case(5)
   allocate(chars(size(values)))
   do i=1,size(values)
    write(chars(i),'(a,i0)')'cluster',values(i)
   end do
   allocate(labels,source=chars)
  case(6)
   allocate(strings(size(values)))
   do i=1,size(values)
    strings(i)%text=repeat('a',1+mod(abs(values(i)),4))
   end do
   allocate(labels,source=strings)
  case(7:9)
   bad=real(values,dp)
   if(size(bad)>0)then
    select case(kind_)
    case(7);bad(1)=ieee_value(0._dp,ieee_quiet_nan)
    case(8);bad(1)=ieee_value(0._dp,ieee_positive_inf)
    case(9);bad(1)=ieee_value(0._dp,ieee_negative_inf)
    end select
   end if
   allocate(labels,source=bad)
  case(10);allocate(labels,source=cmplx(values,0,dp))
  case(11:13,16)
   z=cmplx(real(values,dp),real(mod(values,3),dp),dp)
   if(kind_==12.or.kind_==16)then
    if(size(z)>0)z(1)=cmplx(1._dp,ieee_value(0._dp,ieee_quiet_nan),dp)
    if(size(z)>1)z(2)=cmplx(ieee_value(0._dp,ieee_quiet_nan),2._dp,dp)
   end if
   if(kind_==13.or.kind_==16)then
    allocate(labels,source=cmplx(z,kind=real32))
   else
    allocate(labels,source=z)
   end if
  case(14:15)
   bad=real(values,dp)+.5_dp
   if(size(bad)>0)bad(1)=ieee_value(0._dp,ieee_quiet_nan)
   if(size(bad)>1)bad(2)=ieee_value(0._dp,ieee_negative_inf)
   if(size(bad)>2)bad(3)=ieee_value(0._dp,ieee_positive_inf)
   if(size(bad)>3)bad(4)=-0._dp
   if(size(bad)>4)bad(5)=0._dp
   if(kind_==15)then
    allocate(labels,source=real(bad,real32))
   else
    allocate(labels,source=bad)
   end if
  case default;allocate(labels,source=values)
  end select
 end subroutine
end program
