program reference_silhouette_driver
 use sklearn_common,only:dp,require
 use sklearn_silhouette,only:silhouette_samples,silhouette_score
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable,target::x(:,:)
 real(dp),allocatable::result(:),before_x(:,:),power,w(:),v(:),vi(:,:),nx(:,:),ny(:,:),marker
 logical,allocatable::square
 class(*),allocatable::ensure,force,sample_size,seed
 type(csr_matrix),target::s
 type(csr_matrix)::before_s
 type(feature_string),allocatable::strings(:)
 integer,allocatable::labels(:),columns(:,:)
 integer(int64),allocatable::long_labels(:)
 character(32),allocatable::characters(:)
 real(dp)::memory,pval,missing
 integer(int64)::requested,seed_value
 integer::n,p,storage,csr_kind,metric,mask,ef,ff,iq,operation,label_kind,nlabels,seed_kind
 integer::nw,nv,nvr,nvc,nxr,nxc,nyr,nyc,unit,out,i
 character(1024)::path
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 character(20),parameter::names(28)=[character(20)::'euclidean','l2','l1','manhattan','cityblock', &
  'sqeuclidean','chebyshev','minkowski','cosine','nan_euclidean','haversine','braycurtis','canberra', &
  'correlation','hamming','dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath', &
  'yule','matching','seuclidean','mahalanobis','precomputed','wminkowski','bad']
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)n,p,storage,csr_kind,metric,mask,ef,ff,iq,operation,label_kind,nlabels,seed_kind
 read(unit,*)nw,nv,nvr,nvc,nxr,nxc,nyr,nyc
 read(unit,*)memory,pval,missing,requested,seed_value
 allocate(x(n,p),labels(nlabels))
 do i=1,n
  read(unit,*)x(i,:)
 end do
 read(unit,*)labels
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
 if(requested/=-99)allocate(sample_size,source=requested)
 select case(seed_kind)
 case(0);allocate(seed,source=seed_value)
 case(1);allocate(seed,source=real(seed_value,dp))
 case(2);allocate(seed,source=seed_value/=0)
 end select
 call finite(ef,ensure);call finite(ff,force)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call ieee_set_halting_mode(ieee_all,.false.)
 s=as_csr(x);before_s=s;before_x=x
 call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,mod(metric+storage,2)==0)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 select case(label_kind)
 case(0);call execute(labels)
 case(1)
  long_labels=9007199254740991_int64+int(labels,int64);call execute(long_labels)
 case(2);call execute(real(labels,dp)*.5_dp+3.25_dp)
 case(3);call execute(real(labels,real32)*.5_real32)
 case(4);call execute(labels/=0)
 case(5)
  allocate(characters(nlabels))
  do i=1,nlabels
   write(characters(i),'(a,i0)')'cluster',labels(i)
  end do
  call execute(characters)
 case(6)
  allocate(strings(nlabels))
  do i=1,nlabels
   strings(i)%text=repeat('a',1+mod(abs(labels(i)),4))
  end do
  call execute(strings)
 case(7)
  allocate(columns(nlabels,1));columns(:,1)=labels;call execute(columns)
 case(8)
  block
   real(dp)::bad(nlabels)
   bad=labels;bad(1)=ieee_value(0._dp,ieee_quiet_nan);call execute(bad)
  end block
 case(9);call execute(cmplx(labels,0))
 case(10)
  allocate(columns(nlabels,2));columns(:,1)=labels;columns(:,2)=labels;call execute(columns)
 end select
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'silhouette changed IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(before_x,[0_int64],size(x))), &
  'silhouette changed dense input')
 call require(all(s%indptr==before_s%indptr).and.all(s%indices==before_s%indices).and. &
  all(transfer(s%data,[0_int64],size(s%data))==transfer(before_s%data,[0_int64],size(s%data))), &
  'silhouette changed raw CSR input')
 call get_command_argument(2,path);open(newunit=out,file=trim(path),status='replace')
 write(out,*)size(result)
 write(out,'(*(es26.17e3,1x))')result
 close(out)
contains
 subroutine execute(y)
  class(*),intent(in)::y(..)
  if(operation==0)then
   if(metric>=100)then
    if(storage==0)then
     result=silhouette_samples(x,y,metric=callback,working_memory=memory)
    else
     result=silhouette_samples(s,y,metric=callback,working_memory=memory)
    end if
   else if(storage==0)then
    result=silhouette_samples(x,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
     missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure, &
     force_all_finite=force,working_memory=memory)
   else
    result=silhouette_samples(s,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
     missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure, &
     force_all_finite=force,working_memory=memory)
   end if
  else
   allocate(result(1))
   if(metric>=100)then
    if(storage==0)then
     result(1)=silhouette_score(x,y,metric=callback,working_memory=memory,sample_size=sample_size,random_state=seed)
    else
     result(1)=silhouette_score(s,y,metric=callback,working_memory=memory,sample_size=sample_size,random_state=seed)
    end if
   else if(storage==0)then
    result(1)=silhouette_score(x,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
     missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure, &
     force_all_finite=force,working_memory=memory,sample_size=sample_size,random_state=seed)
   else
    result(1)=silhouette_score(s,y,metric=names(metric+1),p=power,squared=square,w=w,v=v,vi=vi, &
     missing_values=marker,x_norm_squared=nx,y_norm_squared=ny,ensure_all_finite=ensure, &
     force_all_finite=force,working_memory=memory,sample_size=sample_size,random_state=seed)
   end if
  end if
 end subroutine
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
  real(dp)::value
  select case(metric)
  case(100);value=sum(abs(a-b))
  case(101);value=sum(abs(a-b))+.1_dp*sum(a)
  case(102);value=-0._dp
  case(103);value=ieee_value(0._dp,ieee_positive_inf)
  case(104);value=ieee_value(0._dp,ieee_quiet_nan)
  case(105);value=-sum(abs(a-b))
  case(106);value=0;if(all(a==b))value=-1
  case(107);value=-1
  end select
 end function
end program
