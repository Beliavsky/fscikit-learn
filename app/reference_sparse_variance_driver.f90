program reference_sparse_variance_driver
 use sklearn_common,only:dp
 use sklearn_feature_selection,only:variance_threshold
 use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(variance_threshold)::model
 type(csc_matrix)::x,q,back
 type(csr_matrix)::rows,z
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::dense(:,:),selected(:,:),restored(:,:)
 logical,allocatable::mask(:)
 integer::u,v,c,cases,fit,query,action,ns
 integer,allocatable::before(:),after(:)
 real(dp)::threshold,qthreshold
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));read(u,*)cases
 do c=1,cases
  read(u,*)fit,query,action,threshold,qthreshold;call read_csc(x);call read_csc(q)
  model=variance_threshold();model%threshold=threshold;call random_seed(get=before)
  if(action==1)z=model%transform(q)
  select case(fit)
  case(0);dense=x%to_dense();call model%fit(dense)
  case(1);rows=csr_from_csc(x);call model%fit(rows)
  case(2);call model%fit(x)
  case(3);z=model%fit_transform(x)
  end select
  write(v,*)'BEGIN',c
  call emit('variances',model%variances_);call emit('metadata',real([model%n_features_in_],dp))
  mask=model%get_support();call emit('fit_support',merge(1._dp,0._dp,mask))
  model%threshold=qthreshold;mask=model%get_support();call emit('support',merge(1._dp,0._dp,mask))
  call emit('indices',real(model%get_support_indices(),dp));names=model%get_feature_names_out();call emit_names(names)
  if(query==0)then
   dense=q%to_dense();selected=model%transform(dense);call emit_dense('result',selected)
   if(count(mask)>0.and.action/=2)then
    restored=model%inverse_transform(selected);call emit_dense('inverse',restored)
   end if
  else
   if(query==1)then
    rows=csr_from_csc(q);z=model%transform(rows)
   else
    z=model%transform(q)
   end if
   call emit_csr('result',z)
   if(count(mask)>0.and.action/=2)then
    if(query==1)then
     back=model%inverse_transform(z)
    else
     back=csc_from_csr(z);back=model%inverse_transform(back)
    end if
    call emit_csc('inverse',back)
   end if
  end if
  call emit_csc('input',x);call emit_csc('query',q)
  call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
  write(v,*)'END',c
 end do
contains
 subroutine emit_names(names)
  type(feature_string),intent(in)::names(:)
  real(dp),allocatable::codes(:)
  integer::i,j,n,k
  n=0
  do i=1,size(names);n=n+len(names(i)%text)+1;end do
  allocate(codes(n));k=0
  do i=1,size(names)
   do j=1,len(names(i)%text);k=k+1;codes(k)=iachar(names(i)%text(j:j));end do
   k=k+1;codes(k)=0
  end do
  call emit('names',codes)
 end subroutine
 subroutine read_csc(a)
  type(csc_matrix),intent(out)::a
  integer::n
  read(u,*)a%n_rows,a%n_cols,n;allocate(a%indptr(a%n_cols+1),a%indices(n),a%data(n))
  read(u,*)a%indptr;read(u,*)a%indices;read(u,*)a%data
 end subroutine
 subroutine emit_dense(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:,:)
  call emit(name//'_shape',real(shape(a),dp));call emit(name//'_ptr',[real(dp)::]);call emit(name//'_idx',[real(dp)::])
  call emit(name//'_data',reshape(a,[size(a)]))
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
