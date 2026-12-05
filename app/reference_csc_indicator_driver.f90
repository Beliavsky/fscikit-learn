program reference_csc_indicator_driver
 use sklearn_common,only:dp
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_csc,only:csc_matrix,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(missing_indicator)::model
 type(csc_matrix)::x,q,z
 type(csr_matrix)::rows,result
 type(feature_string),allocatable::names(:)
 logical,allocatable::dense(:,:)
 real(dp),allocatable::input_dense(:,:)
 integer::u,v,c,cases,fit,output,features,err,qfeatures,qerr,action,refit,input_kind,ns
 integer,allocatable::before(:),after(:)
 real(dp)::marker
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));read(u,*)cases
 do c=1,cases
  read(u,*)fit,output,features,err,qfeatures,qerr,action,refit,input_kind,marker
  call read_csc(x);call read_csc(q);call random_seed(get=before)
  model=missing_indicator();model%missing_values=marker;model%error_on_new=err/=0
  if(features==1)model%features='all'
  if(features==2)model%features='bad'
  if(action==1)z=model%transform(q)
  select case(fit)
  case(0);input_dense=x%to_dense();call model%fit(input_dense)
  case(1);call model%fit(x)
  case(2)
   select case(output)
   case(0);dense=model%fit_transform_dense(x)
   case(1);z=model%fit_transform_csc(x)
   case(2);result=model%fit_transform_csr(x)
   end select
  case(3);rows=csr_from_csc(x);call model%fit(rows)
  end select
  write(v,*)'BEGIN',c
  call emit('features',real(model%features_,dp));call emit('metadata',real([model%n_features_in_],dp))
  names=model%get_feature_names_out();call emit_names(names)
  select case(output)
  case(0);dense=model%transform_dense(x);call emit_dense('train',dense)
  case(1);z=model%transform_csc(x);call emit_csc('train',z)
  case(2);result=model%transform_csr(x);call emit_csr('train',result)
  end select
  model%error_on_new=qerr/=0
  if(qfeatures==1)then
   model%features='all'
  else
   model%features='missing-only'
  end if
  if(input_kind==0)then
   input_dense=q%to_dense();dense=model%transform_dense(input_dense);call emit_dense('result',dense)
  else
   select case(output)
   case(0);dense=model%transform_dense(q);call emit_dense('result',dense)
   case(1);z=model%transform(q);call emit_csc('result',z)
   case(2);result=model%transform_csr(q);call emit_csr('result',result)
   end select
  end if
  if(refit/=0)then
   call model%fit(q);call emit('refit_features',real(model%features_,dp));call emit('refit_metadata',real([model%n_features_in_],dp))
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
  logical,intent(in)::a(:,:)
  call emit(name//'_shape',real(shape(a),dp));call emit(name//'_ptr',[real(dp)::]);call emit(name//'_idx',[real(dp)::])
  call emit(name//'_data',reshape(merge(1._dp,0._dp,a),[size(a)]))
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
