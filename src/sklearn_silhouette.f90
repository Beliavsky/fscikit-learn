! sklearn 1.6.1 metrics/cluster/_unsupervised.py silhouette functions (BSD).
! Typed labels, immutable storage and per-call memory controls are native MIT adapters.
module sklearn_silhouette
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_pairwise_reductions,only:row_view
 use sklearn_pairwise_distances,only:pairwise_distances,pairwise_distances_csr,pairwise_self_parameters
 use sklearn_label_encoding,only:real_label_encoder,string_label_encoder
 use sklearn_feature_extraction,only:feature_string
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::silhouette_samples,silhouette_score,silhouette_metric
 abstract interface
  function silhouette_metric(x,y)result(value)
   import dp
   real(dp),intent(in)::x(:),y(:)
   real(dp)::value
  end function
 end interface
 interface silhouette_samples
  module procedure samples_dense,samples_sparse,samples_dense_callback,samples_sparse_callback
 end interface
 interface silhouette_score
  module procedure score_dense,score_sparse,score_dense_callback,score_sparse_callback
 end interface
contains
 subroutine check_view(a)
  type(row_view),intent(in)::a
  call require(a%n>0.and.a%p>0,'silhouette X must be nonempty')
  if(associated(a%dense))then
   call require(all(ieee_is_finite(a%dense)),'silhouette X must be finite')
  else
   call a%sparse%validate()
   call require(all(ieee_is_finite(a%sparse%data)),'silhouette CSR data must be finite')
  end if
 end subroutine
 function integer_codes(labels)result(codes)
  integer(int64),intent(in)::labels(:)
  integer,allocatable::codes(:)
  integer(int64),allocatable::values(:),work(:)
  integer::n,width,start,middle,last,left,right,i,k,count_,lo,hi
  n=size(labels);values=labels;allocate(work(n),codes(n));width=1
  do while(width<n)
   start=1
   do while(start<=n)
    middle=start+min(width,n-start+1)-1;last=middle+min(width,n-middle)
    left=start;right=middle+1
    do k=start,last
     if(left>middle)then
      work(k)=values(right);right=right+1
     else if(right>last)then
      work(k)=values(left);left=left+1
     else if(values(right)<values(left))then
      work(k)=values(right);right=right+1
     else
      work(k)=values(left);left=left+1
     end if
    end do
    start=last+1
   end do
   values=work
   if(width>n/2)exit
   width=2*width
  end do
  count_=0
  do i=1,n
   if(count_>0)then
    if(values(i)==values(count_))cycle
   end if
   count_=count_+1;values(count_)=values(i)
  end do
  do i=1,n
   lo=1;hi=count_
   do while(lo<hi)
    middle=lo+(hi-lo)/2
    if(values(middle)<labels(i))then
     lo=middle+1
    else
     hi=middle
    end if
   end do
   codes(i)=lo
  end do
 end function
 function vector_codes(labels)result(codes)
  class(*),intent(in)::labels(:)
  integer,allocatable::codes(:)
  type(real_label_encoder)::real_encoder
  type(string_label_encoder)::string_encoder
  select type(labels)
  type is(integer);codes=integer_codes(int(labels,int64))
  type is(integer(int64));codes=integer_codes(labels)
  type is(real(dp))
   call require(all(ieee_is_finite(labels)),'silhouette labels must be finite')
   codes=real_encoder%fit_transform(labels)+1
  type is(real(real32))
   call require(all(ieee_is_finite(labels)),'silhouette labels must be finite')
   codes=real_encoder%fit_transform(real(labels,dp))+1
  type is(logical);codes=integer_codes(int(merge(1,0,labels),int64))
  type is(character(*));codes=string_encoder%fit_transform(labels)+1
  type is(feature_string);codes=string_encoder%fit_transform(labels)+1
  class default;call require(.false.,'unsupported silhouette label type')
  end select
 end function
 function encode_labels(labels,n)result(codes)
  class(*),intent(in)::labels(..)
  integer,intent(in)::n
  integer,allocatable::codes(:)
  select rank(labels)
  rank(1)
   call require(size(labels)==n,'silhouette label count mismatch');codes=vector_codes(labels)
  rank(2)
   call require(size(labels,1)==n.and.size(labels,2)==1,'silhouette labels require a vector or single column')
   codes=vector_codes(labels(:,1))
  rank default;call require(.false.,'silhouette labels require a vector or single column')
  end select
 end function
 integer(int64)function random_seed(random_state)result(seed)
  class(*),optional,intent(in)::random_state
  seed=0
  if(present(random_state))then
   select type(random_state)
   type is(integer);seed=int(random_state,int64)
   type is(integer(int64));seed=random_state
   type is(logical);seed=int(merge(1,0,random_state),int64)
   class default;call require(.false.,'silhouette random_state requires an integer seed')
   end select
  end if
  call require(seed>=0.and.seed<=int(z'FFFFFFFF',int64),'silhouette random_state must fit uint32')
 end function
 function sampled_rows(n,sample_size,seed)result(rows)
  integer,intent(in)::n
  class(*),intent(in)::sample_size
  integer(int64),intent(in)::seed
  integer,allocatable::rows(:),order(:)
  integer(int64)::requested
  integer::i,j,tmp
  type(legacy_random_state)::rng
  requested=0
  select type(sample_size)
  type is(integer);requested=int(sample_size,int64)
  type is(integer(int64));requested=sample_size
  type is(logical);requested=int(merge(1,0,sample_size),int64)
  class default;call require(.false.,'silhouette sample_size requires a positive integer')
  end select
  call require(requested>0,'silhouette sample_size requires a positive integer')
  order=[(i,i=1,n)];call seed_legacy_uint32(rng,seed)
  do i=n,2,-1
   j=rng%integer_index(i);tmp=order(i);order(i)=order(j);order(j)=tmp
  end do
  rows=order(:int(min(requested,int(n,int64))))
 end function
 function sparse_rows(x,rows,columns)result(y)
  type(csr_matrix),intent(in)::x
  integer,intent(in)::rows(:)
  logical,optional,intent(in)::columns
  type(csr_matrix)::y
  integer,allocatable::map(:),indices(:)
  real(dp),allocatable::values(:)
  integer::i,j,k,column,total
  logical::subset_columns
  subset_columns=.false.;if(present(columns))subset_columns=columns
  if(subset_columns)then
   call require(maxval(rows)<=x%n_cols,'sampled precomputed column index is out of range')
   allocate(map(x%n_rows));map=0;map(rows)=[(i,i=1,size(rows))]
  end if
  total=0
  do i=1,size(rows)
   total=total+x%indptr(rows(i)+1)-x%indptr(rows(i))
  end do
  y%n_rows=size(rows);y%n_cols=x%n_cols
  if(subset_columns)y%n_cols=size(rows)
  allocate(y%indptr(size(rows)+1),indices(total),values(total));k=1;y%indptr(1)=1
  do i=1,size(rows)
   do j=x%indptr(rows(i)),x%indptr(rows(i)+1)-1
    column=x%indices(j)
    if(subset_columns)then
     if(column>x%n_rows)cycle
     column=map(column);if(column==0)cycle
    end if
    indices(k)=column;values(k)=x%data(j);k=k+1
   end do
   y%indptr(i+1)=k
  end do
  y%indices=indices(:k-1);y%data=values(:k-1)
 end function
 recursive real(dp)function numpy_sum(x)result(total)
  real(dp),intent(in)::x(:)
  real(dp)::part(8)
  integer::n,i,j,whole,split
  n=size(x);total=-0._dp
  if(n<8)then
   do i=1,n
    total=total+x(i)
   end do
  else if(n<=128)then
   part=x(:8);whole=n-mod(n,8)
   do i=9,whole,8
    do j=1,8
     part(j)=part(j)+x(i+j-1)
    end do
   end do
   total=((part(1)+part(2))+(part(3)+part(4)))+((part(5)+part(6))+(part(7)+part(8)))
   do i=whole+1,n
    total=total+x(i)
   end do
  else
   split=n/2;split=split-mod(split,8);total=numpy_sum(x(:split))+numpy_sum(x(split+1:))
  end if
  total=0._dp+total
 end function
 real(dp)function reduced_value(totals,code,freq)result(value)
  real(dp),intent(in)::totals(:)
  integer,intent(in)::code,freq(:)
  real(dp)::a,b,next_,denominator
  integer::j
  a=totals(code)/real(freq(code)-1,dp);b=ieee_value(0._dp,ieee_positive_inf)
  do j=1,size(freq)
   if(j==code)cycle
   next_=totals(j)/real(freq(j),dp)
   if(ieee_is_nan(next_))then
    b=next_;exit
   end if
   if(next_<=b)b=next_
  end do
  denominator=max(a,b)
  if(ieee_is_nan(a).or.ieee_is_nan(b))denominator=ieee_value(0._dp,ieee_quiet_nan)
  value=(b-a)/denominator
  if(ieee_is_nan(value))then
   value=0
  else if(.not.ieee_is_finite(value))then
   value=sign(huge(1._dp),value)
  end if
 end function
 subroutine nested_finite(value,relaxed,deprecated,result_)
  class(*),optional,intent(in)::value
  logical,intent(in)::relaxed,deprecated
  class(*),allocatable,intent(out)::result_
  logical::numeric,valid,truth,sentinel
  if(.not.present(value))return
  sentinel=.false.
  select type(value)
  type is(character(*));sentinel=deprecated.and.value=='deprecated'
  end select
  if(relaxed.and..not.sentinel)then
   ! Nested sklearn validation is skipped; builtin distances ignore this value.
   allocate(result_,source=.true.);return
  end if
  numeric=.true.;valid=.false.;truth=.false.
  select type(value)
  type is(integer);valid=value==0.or.value==1;truth=value==1
  type is(integer(int64));valid=value==0.or.value==1;truth=value==1
  type is(real(dp));valid=value==0.or.value==1;truth=value==1
  type is(real(real32));valid=value==0.or.value==1;truth=value==1
  type is(complex);valid=value==0.or.value==1;truth=value==1
  type is(complex(dp));valid=value==0.or.value==1;truth=value==1
  class default;numeric=.false.
  end select
  if(numeric.and.valid)then
   allocate(result_,source=truth)
  else
   allocate(result_,source=value)
  end if
 end subroutine
 function evaluate(a,codes,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
   ensure_all_finite,force_all_finite,working_memory,callback)result(values)
  type(row_view),intent(in)::a
  integer,intent(in)::codes(:)
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),missing_values,working_memory
  real(dp),optional,target,intent(in)::v(:),vi(:,:)
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  procedure(silhouette_metric),optional::callback
  real(dp),allocatable::values(:),totals(:),d(:,:),probe(:,:)
  real(dp),allocatable,target::av(:),avi(:,:)
  real(dp),pointer::vp(:),vip(:,:)
  type(csr_matrix),target::slice,sparse
  integer,allocatable::freq(:),rows(:)
  integer::i,j,k,n,first,last,block_rows,own
  real(dp)::memory,capacity,diagonal
  character(:),allocatable::name
  class(*),allocatable::nested_ensure,nested_force
  logical::builtin
  n=a%n;allocate(freq(maxval(codes)));freq=0
  do i=1,n
   freq(codes(i))=freq(codes(i))+1
  end do
  call require(size(freq)>1.and.size(freq)<n,'invalid number of clusters')
  allocate(values(n),totals(size(freq)));name='euclidean';if(present(metric))name=trim(metric)
  builtin=any(name==[character(16)::'euclidean','l2','l1','manhattan','cityblock','cosine','nan_euclidean','haversine'])
  call nested_finite(ensure_all_finite,builtin,.false.,nested_ensure)
  call nested_finite(force_all_finite,builtin,.true.,nested_force)
  nullify(vp,vip)
  if(present(v))vp=>v
  if(present(vi))vip=>vi
  if(name=='precomputed'.and..not.present(callback))then
   call require(a%p==n,'precomputed silhouette distances must be square')
   if(associated(a%dense))then
    do i=1,n
     call require(abs(a%dense(i,i))<=100*epsilon(1._dp),'precomputed silhouette diagonal must be zero')
    end do
    call require(all(a%dense>=0),'precomputed silhouette distances must be nonnegative')
    probe=pairwise_distances(a%dense(:1,:),a%dense,metric='precomputed', &
      ensure_all_finite=nested_ensure,force_all_finite=nested_force)
    do i=1,n
     totals=0
     do j=1,n
      totals(codes(j))=totals(codes(j))+a%dense(i,j)
     end do
     values(i)=reduced_value(totals,codes(i),freq)
    end do
   else
    do i=1,n
     diagonal=0
     do j=a%sparse%indptr(i),a%sparse%indptr(i+1)-1
      if(a%sparse%indices(j)==i)diagonal=diagonal+a%sparse%data(j)
     end do
     call require(abs(diagonal)<=100*epsilon(1._dp),'precomputed silhouette diagonal must be zero')
    end do
    sparse=pairwise_distances_csr(a%sparse,ensure_all_finite=nested_ensure,force_all_finite=nested_force)
    do i=1,n
     totals=0
     do j=sparse%indptr(i),sparse%indptr(i+1)-1
      own=codes(sparse%indices(j));totals(own)=totals(own)+sparse%data(j)
     end do
     values(i)=reduced_value(totals,codes(i),freq)
    end do
   end if
   return
  end if
  if(name=='seuclidean'.and..not.present(v).or.name=='mahalanobis'.and..not.present(vi))then
   call require(associated(a%dense),'automatic SciPy silhouette parameters require dense input')
   call pairwise_self_parameters(a%dense,name,av,avi)
   if(name=='seuclidean')vp=>av
   if(name=='mahalanobis')vip=>avi
  end if
  memory=1024;if(present(working_memory))memory=working_memory
  call require(ieee_is_finite(memory),'silhouette working_memory must be finite')
  capacity=memory*1048576._dp
  call require(ieee_is_finite(capacity),'silhouette working_memory exceeds finite range')
  capacity=anint((capacity-modulo(capacity,8._dp*n))/(8._dp*n));block_rows=n
  if(capacity<1)then
   block_rows=1
  else if(capacity<n)then
   block_rows=int(floor(capacity))
  end if
  do first=1,n,block_rows
   last=min(n,first+block_rows-1)
   if(associated(a%dense))then
    if(present(callback))then
     if(block_rows>=n)then
      d=pairwise_distances(a%dense,metric=callback)
     else
      d=pairwise_distances(a%dense(first:last,:),a%dense,metric=callback)
     end if
    else if(block_rows>=n)then
     d=pairwise_distances(a%dense,metric=name,p=p,squared=squared,w=w,v=vp,vi=vip,missing_values=missing_values, &
       x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared, &
       ensure_all_finite=nested_ensure,force_all_finite=nested_force)
    else
     d=pairwise_distances(a%dense(first:last,:),a%dense,metric=name,p=p,squared=squared,w=w,v=vp,vi=vip, &
       missing_values=missing_values,x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared, &
       ensure_all_finite=nested_ensure,force_all_finite=nested_force)
    end if
   else
    if(block_rows<n)then
     rows=[(i,i=first,last)];slice=sparse_rows(a%sparse,rows)
    end if
    if(present(callback))then
     if(block_rows>=n)then
      d=pairwise_distances(a%sparse,metric=callback)
     else
      d=pairwise_distances(slice,a%sparse,metric=callback)
     end if
    else if(block_rows>=n)then
     d=pairwise_distances(a%sparse,metric=name,p=p,squared=squared,w=w,v=vp,vi=vip,missing_values=missing_values, &
       x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared, &
       ensure_all_finite=nested_ensure,force_all_finite=nested_force)
    else
     d=pairwise_distances(slice,a%sparse,metric=name,p=p,squared=squared,w=w,v=vp,vi=vip,missing_values=missing_values, &
       x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared, &
       ensure_all_finite=nested_ensure,force_all_finite=nested_force)
    end if
   end if
   if(.not.present(callback).and.(name=='euclidean'.or.name=='l2'))then
    do i=first,last
     d(i-first+1,i)=0
    end do
   end if
   do i=first,last
    totals=0
    do j=1,n
     own=codes(j);totals(own)=totals(own)+d(i-first+1,j)
    end do
    values(i)=reduced_value(totals,codes(i),freq)
   end do
  end do
 end function
 function score_value(a,codes,sample_size,random_state,metric,p,squared,w,v,vi,missing_values, &
   x_norm_squared,y_norm_squared,ensure_all_finite,force_all_finite,working_memory,callback)result(value)
  type(row_view),intent(in)::a
  integer,intent(in)::codes(:)
  class(*),optional,intent(in)::sample_size,random_state
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),missing_values,working_memory
  real(dp),optional,target,intent(in)::v(:),vi(:,:)
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  procedure(silhouette_metric),optional::callback
  real(dp)::value
  real(dp),allocatable::samples(:)
  real(dp),allocatable,target::subset(:,:)
  type(csr_matrix),target::sparse
  type(row_view)::b
  integer,allocatable::rows(:),selected_codes(:)
  integer(int64)::seed
  logical::precomputed
  seed=random_seed(random_state);b=a;selected_codes=codes
  if(present(sample_size))then
   rows=sampled_rows(a%n,sample_size,seed);selected_codes=integer_codes(int(codes(rows),int64))
   precomputed=.false.;if(present(metric))precomputed=metric=='precomputed'
   b%n=size(rows)
   if(associated(a%dense))then
    if(precomputed)then
     call require(maxval(rows)<=a%p,'sampled precomputed column index is out of range')
     subset=a%dense(rows,rows);b%p=size(rows)
    else
     subset=a%dense(rows,:)
    end if
    b%dense=>subset
   else
    sparse=sparse_rows(a%sparse,rows,precomputed);b%sparse=>sparse;b%p=sparse%n_cols
   end if
  end if
  samples=evaluate(b,selected_codes,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
    ensure_all_finite,force_all_finite,working_memory,callback)
  value=numpy_sum(samples)/real(size(samples),dp)
 end function
 function samples_dense(x,labels,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared,&
    ensure_all_finite,force_all_finite,working_memory)result(value)
  real(dp),target,intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),missing_values,working_memory
  real(dp),optional,target,intent(in)::v(:),vi(:,:)
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  real(dp),allocatable::value(:)
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  call check_view(a);codes=encode_labels(labels,a%n)
  value=evaluate(a,codes,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared,ensure_all_finite,&
    force_all_finite,working_memory)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function samples_dense_callback(x,labels,metric,working_memory)result(value)
  real(dp),target,intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  procedure(silhouette_metric)::metric
  real(dp),optional,intent(in)::working_memory
  real(dp),allocatable::value(:)
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  call check_view(a);codes=encode_labels(labels,a%n)
  value=evaluate(a,codes,working_memory=working_memory,callback=metric)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function samples_sparse(x,labels,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared,&
    ensure_all_finite,force_all_finite,working_memory)result(value)
  type(csr_matrix),target,intent(in)::x
  class(*),intent(in)::labels(..)
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),missing_values,working_memory
  real(dp),optional,target,intent(in)::v(:),vi(:,:)
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  real(dp),allocatable::value(:)
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  call check_view(a);codes=encode_labels(labels,a%n)
  value=evaluate(a,codes,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared,ensure_all_finite,&
    force_all_finite,working_memory)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function samples_sparse_callback(x,labels,metric,working_memory)result(value)
  type(csr_matrix),target,intent(in)::x
  class(*),intent(in)::labels(..)
  procedure(silhouette_metric)::metric
  real(dp),optional,intent(in)::working_memory
  real(dp),allocatable::value(:)
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  call check_view(a);codes=encode_labels(labels,a%n)
  value=evaluate(a,codes,working_memory=working_memory,callback=metric)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function score_dense(x,labels,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared,&
    ensure_all_finite,force_all_finite,working_memory,sample_size,random_state)result(value)
  real(dp),target,intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),missing_values,working_memory
  real(dp),optional,target,intent(in)::v(:),vi(:,:)
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  class(*),optional,intent(in)::sample_size,random_state
  real(dp)::value
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  call check_view(a);codes=encode_labels(labels,a%n)
  value=score_value(a,codes,sample_size,random_state,metric,p,squared,w,v,vi,missing_values,x_norm_squared,&
    y_norm_squared,ensure_all_finite,force_all_finite,working_memory)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function score_dense_callback(x,labels,metric,working_memory,sample_size,random_state)result(value)
  real(dp),target,intent(in)::x(:,:)
  class(*),intent(in)::labels(..)
  procedure(silhouette_metric)::metric
  real(dp),optional,intent(in)::working_memory
  class(*),optional,intent(in)::sample_size,random_state
  real(dp)::value
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  call check_view(a);codes=encode_labels(labels,a%n)
  value=score_value(a,codes,sample_size,random_state,working_memory=working_memory,callback=metric)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function score_sparse(x,labels,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared,&
    ensure_all_finite,force_all_finite,working_memory,sample_size,random_state)result(value)
  type(csr_matrix),target,intent(in)::x
  class(*),intent(in)::labels(..)
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),missing_values,working_memory
  real(dp),optional,target,intent(in)::v(:),vi(:,:)
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  class(*),optional,intent(in)::sample_size,random_state
  real(dp)::value
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  call check_view(a);codes=encode_labels(labels,a%n)
  value=score_value(a,codes,sample_size,random_state,metric,p,squared,w,v,vi,missing_values,x_norm_squared,&
    y_norm_squared,ensure_all_finite,force_all_finite,working_memory)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function score_sparse_callback(x,labels,metric,working_memory,sample_size,random_state)result(value)
  type(csr_matrix),target,intent(in)::x
  class(*),intent(in)::labels(..)
  procedure(silhouette_metric)::metric
  real(dp),optional,intent(in)::working_memory
  class(*),optional,intent(in)::sample_size,random_state
  real(dp)::value
  type(row_view)::a
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  call check_view(a);codes=encode_labels(labels,a%n)
  value=score_value(a,codes,sample_size,random_state,working_memory=working_memory,callback=metric)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
