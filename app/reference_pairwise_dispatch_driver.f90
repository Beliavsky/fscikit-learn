program reference_pairwise_dispatch_driver
 use sklearn_common,only:dp,require
 use sklearn_pairwise_distances,only:pairwise_distances,pairwise_distances_csr
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 real(dp),allocatable,target::x(:,:),y(:,:)
 real(dp),allocatable::d(:,:),power,w(:),v(:),vi(:,:),nx(:,:),ny(:,:)
 real(dp)::pval,missing
 real(dp),allocatable::marker
 real(dp),allocatable::bx(:,:),by(:,:)
 logical,allocatable::square
 class(*),allocatable::ensure,force
 type(csr_matrix),target::s,t
 type(csr_matrix)::bs,bt,result_sparse
 integer::n,p,m,q,storage,csr_kind,metric,mask,ef,ff,iq,nw,nv,nvr,nvc,nxr,nxc,nyr,nyc,unit,out,i
 logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all)),sparse_output
 character(1024)::path
 character(20),parameter::names(28)=[character(20)::'euclidean','l2','l1','manhattan','cityblock', &
  'sqeuclidean','chebyshev','minkowski','cosine','nan_euclidean','haversine','braycurtis','canberra', &
  'correlation','hamming','dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath', &
  'yule','matching','seuclidean','mahalanobis','precomputed','wminkowski','bad']
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)n,p,m,q,storage,csr_kind,metric,mask,ef,ff,iq
 read(unit,*)nw,nv,nvr,nvc,nxr,nxc,nyr,nyc
 read(unit,*)pval,missing
 allocate(x(n,p),y(m,q))
 do i=1,n
  read(unit,*)x(i,:)
 end do
 do i=1,m
  read(unit,*)y(i,:)
 end do
 if(btest(mask,0))allocate(power,source=pval)
 if(btest(mask,1))allocate(square,source=iq/=0)
 if(btest(mask,2))then
  allocate(w(nw));read(unit,*)w
 end if
 if(btest(mask,3))then
  allocate(v(nv));read(unit,*)v
 end if
 if(btest(mask,4))then
  allocate(vi(nvr,nvc))
  do i=1,nvr
   read(unit,*)vi(i,:)
  end do
 end if
 if(btest(mask,6))then
  allocate(nx(nxr,nxc))
  do i=1,nxr
   read(unit,*)nx(i,:)
  end do
 end if
 if(btest(mask,7))then
  allocate(ny(nyr,nyc))
  do i=1,nyr
   read(unit,*)ny(i,:)
  end do
 end if
 close(unit)
 if(btest(mask,5))allocate(marker,source=missing)
 call finite(ef,ensure);call finite(ff,force)
 call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
 call ieee_set_halting_mode(ieee_all,.false.)
 s=as_csr(x);t=as_csr(y);bx=x;by=y;bs=s;bt=t
 call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,before)
 call ieee_set_flag(ieee_all,.false.)
 if(mod(metric+storage,2)==0)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
 sparse_output=metric==25.and.any(storage==[1,2,5,7,9])
 if(sparse_output)then
  select case(storage)
  case(1,9);result_sparse=pairwise_distances_csr(s,t,ensure_all_finite=ensure,force_all_finite=force)
  case(2);result_sparse=pairwise_distances_csr(s,y,ensure_all_finite=ensure,force_all_finite=force)
  case(5);result_sparse=pairwise_distances_csr(s,ensure_all_finite=ensure,force_all_finite=force)
  case(7);result_sparse=pairwise_distances_csr(s,s,ensure_all_finite=ensure,force_all_finite=force)
  end select
 else
  if(metric>=100)then
   select case(storage)
   case(0)
    d=pairwise_distances(x,y,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(1)
    d=pairwise_distances(s,t,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(2)
    d=pairwise_distances(s,y,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(3)
    d=pairwise_distances(x,t,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(4)
    d=pairwise_distances(x,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(5)
    d=pairwise_distances(s,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(6)
    d=pairwise_distances(x,x,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(7)
    d=pairwise_distances(s,s,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(8)
    d=pairwise_distances(x,y,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   case(9)
    d=pairwise_distances(s,t,metric=callback,ensure_all_finite=ensure,force_all_finite=force)
   end select
  else
   select case(storage)
   case(0)
    d=pairwise_distances(x,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(1)
    d=pairwise_distances(s,t,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(2)
    d=pairwise_distances(s,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(3)
    d=pairwise_distances(x,t,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(4)
    d=pairwise_distances(x,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(5)
    d=pairwise_distances(s,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(6)
    d=pairwise_distances(x,x,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(7)
    d=pairwise_distances(s,s,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(8)
    d=pairwise_distances(x,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   case(9)
    d=pairwise_distances(s,t,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
      missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure,force_all_finite=force)
   end select
  end if
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
 call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'distance dispatch changed IEEE state')
 call require(equal(reshape(x,[size(x)]),reshape(bx,[size(bx)])),'dense X was modified')
 call require(equal(reshape(y,[size(y)]),reshape(by,[size(by)])),'dense Y was modified')
 call require(equal(s%data,bs%data).and.all(s%indices==bs%indices).and.all(s%indptr==bs%indptr),'CSR X was modified')
 call require(equal(t%data,bt%data).and.all(t%indices==bt%indices).and.all(t%indptr==bt%indptr),'CSR Y was modified')
 call get_command_argument(2,path);open(newunit=out,file=trim(path),status='replace')
 if(sparse_output)then
  write(out,*)1,result_sparse%n_rows,result_sparse%n_cols
  write(out,*)result_sparse%indptr
  write(out,*)result_sparse%indices
  write(out,'(*(es26.17e3,1x))')result_sparse%data
 else
  write(out,*)0,shape(d)
  write(out,'(*(es26.17e3,1x))')reshape(d,[size(d)])
 end if
 close(out)
contains
 logical function equal(a,b)
  real(dp),intent(in)::a(:),b(:)
  equal=size(a)==size(b)
  if(equal)equal=all(transfer(a,[0_int64],size(a))==transfer(b,[0_int64],size(b)))
 end function
 subroutine finite(code,value)
  integer,intent(in)::code
  class(*),allocatable,intent(out)::value
  select case(code)
  case(0);allocate(value,source=.false.)
  case(1);allocate(value,source=.true.)
  case(2);allocate(value,source='allow-nan')
  case(3);allocate(value,source='bad')
  case(4);allocate(value,source=1)
  case(5);allocate(value,source='deprecated')
  end select
 end subroutine
 function as_csr(a)result(r)
  real(dp),intent(in)::a(:,:)
  type(csr_matrix)::r
  integer::i,j,k,ptr(size(a,1)+1),cols(3*size(a))
  real(dp)::data(3*size(a))
  if(csr_kind/=2)then
   r=csr_from_dense(a,store_zeros=csr_kind==1);return
  end if
  k=1;ptr(1)=1
  do i=1,size(a,1)
   do j=size(a,2),1,-1
    cols(k:k+2)=j;data(k:k+2)=[.6_dp*a(i,j),.4_dp*a(i,j),0._dp];k=k+3
   end do
   ptr(i+1)=k
  end do
  r=csr_from_arrays(size(a,1),size(a,2),ptr,cols,data)
 end function
 function callback(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::value,u(size(a)),r(size(b))
  select case(metric)
  case(100);value=sum(abs(a-b))
  case(101);value=dot_product(a,b)+1+pval*(sum(a)-sum(b))
  case(102);value=-0._dp
  case(103);value=ieee_value(0._dp,ieee_positive_inf)
  case(104);value=ieee_value(0._dp,ieee_quiet_nan)
  case(105);value=-sum(abs(a-b))
  case(106)
   u=a;r=b;where(ieee_is_nan(u))u=0
   where(ieee_is_nan(r))r=0
   value=sum(abs(u-r))
  case default;call require(.false.,'unknown distance callback')
  end select
 end function

end program
