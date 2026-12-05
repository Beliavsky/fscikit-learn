program reference_csc_polynomial_driver
 use sklearn_common,only:dp
 use sklearn_polynomial,only:polynomial_features
 use sklearn_csc,only:csc_matrix,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(polynomial_features)::model
 type(csc_matrix)::x,q,z
 type(csr_matrix)::rows
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::dense(:,:)
 integer(int64),allocatable::powers(:,:)
 integer(int64)::lo,hi
 integer::u,v,c,cases,bias,interaction,fit,action,ns
 integer,allocatable::before(:),after(:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));read(u,*)cases
 do c=1,cases
  read(u,*)lo,hi,bias,interaction,fit,action;call read_csc(x);call read_csc(q)
  model=polynomial_features();model%min_degree=lo;model%degree=hi
  model%include_bias=bias/=0;model%interaction_only=interaction/=0;call random_seed(get=before)
  if(action==1)z=model%transform(q)
  select case(fit)
  case(0);dense=x%to_dense();call model%fit(dense)
  case(1);call model%fit(x)
  case(2);z=model%fit_transform(x)
  case(3);rows=csr_from_csc(x);call model%fit(rows)
  end select
  write(v,*)'BEGIN',c
  z=model%transform(x);call emit_csc('train',z)
  z=model%transform(q);call emit_csc('result',z)
  call emit('metadata',real([int(model%n_features_in_,int64),model%n_output_features_],dp))
  if(model%n_output_features_>0)then
   powers=model%get_powers();names=model%get_feature_names_out()
   call emit('powers_shape',real(shape(powers),dp));call emit('powers',real(reshape(powers,[size(powers)]),dp))
   call emit_names(names)
  else
   call emit('powers_shape',[0._dp,0._dp]);call emit('powers',[real(dp)::]);call emit('names',[real(dp)::])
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
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
