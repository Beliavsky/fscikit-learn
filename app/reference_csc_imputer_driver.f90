program reference_csc_imputer_driver
 use sklearn_common,only:dp
 use sklearn_simple_impute,only:simple_imputer
 use sklearn_csc,only:csc_matrix,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(simple_imputer)::model
 type(csc_matrix)::x,q,z
 type(csr_matrix)::rows,csr_result
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::dense(:,:),output(:,:)
 integer::u,v,c,cases,fit,query,strategy,keep,add,action,ns,calls
 integer,allocatable::before(:),after(:)
 real(dp)::marker,fill
 character(1024)::path
 character(16),parameter::strategies(0:5)=[character(16)::'mean','median','most_frequent','constant','callable','bad']
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));read(u,*)cases
 do c=1,cases
  read(u,*)fit,query,strategy,keep,add,action,marker,fill
  call read_csc(x);call read_csc(q);call random_seed(get=before);calls=0
  model=simple_imputer();model%strategy=strategies(strategy);model%keep_empty_features=keep/=0
  model%add_indicator=add/=0;model%missing_values=marker;model%fill_value=fill
  if(strategy==4)model%statistic=>first_value
  if(action==1)z=model%transform(q)
  select case(fit)
  case(0);dense=x%to_dense();call model%fit(dense)
  case(1);call model%fit(x)
  case(2);z=model%fit_transform(x)
  case(3);rows=csr_from_csc(x);call model%fit(rows)
  end select
  write(v,*)'BEGIN',c
  call emit('statistics',model%statistics_);call emit('metadata',real([model%n_features_in_,model%indicator_%n_features_in_],dp))
  if(allocated(model%indicator_%features_))then
   call emit('indicator_features',real(model%indicator_%features_,dp))
  else
   call emit('indicator_features',[real(dp)::])
  end if
  names=model%get_feature_names_out();call emit_names(names)
  if(action/=2)then
   z=model%transform(x);call emit_csc('train',z)
   select case(query)
   case(0);dense=q%to_dense();output=model%transform(dense);call emit_dense('result',output)
   case(1);z=model%transform(q);call emit_csc('result',z)
   case(2);rows=csr_from_csc(q);csr_result=model%transform(rows);call emit_csr('result',csr_result)
   end select
  end if
  call emit_csc('input',x);call emit_csc('query',q)
  call random_seed(get=after);call emit('preserved',real([calls,merge(1,0,all(before==after))],dp))
  write(v,*)'END',c
 end do
contains
 function first_value(a)result(value)
  real(dp),intent(in)::a(:)
  real(dp)::value
  calls=calls+1;value=-777;if(size(a)>0)value=a(1)
 end function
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
