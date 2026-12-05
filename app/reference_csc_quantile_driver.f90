program reference_csc_quantile_driver
 use sklearn_common,only:dp
 use sklearn_quantile_transform,only:quantile_transformer,quantile_transform,quantile_transform_rows
 use sklearn_csc,only:csc_matrix
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(quantile_transformer)::model
 type(csc_matrix)::x,q,z,back,original_x,original_q
 type(csr_matrix)::rows
 real(dp),allocatable::dense(:,:),dense_q(:,:),a(:,:),b(:,:)
 integer,allocatable::before(:),after(:)
 integer::u,v,n,cases,c,fit,query,nq,subsample,seed,ignore,normal,axis,action
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=n);allocate(before(n),after(n));read(u,*)cases
 do c=1,cases
  read(u,*)fit,query,nq,subsample,seed,ignore,normal,axis,action
  call read_csc(x);call read_csc(q);original_x=x;original_q=q;call random_seed(get=before)
  model=quantile_transformer();model%n_quantiles=nq;model%subsample=subsample;model%random_state=seed
  model%ignore_implicit_zeros=ignore/=0
  if(normal==1)model%output_distribution='normal'
  if(normal==2)model%output_distribution='bad'
  if(action==2)z=model%transform(q)
  if(action/=1)then
   if(fit==0)then
    dense=x%to_dense();call model%fit(dense)
   else if(fit==2)then
    z=model%fit_transform(x)
   else
    call model%fit(x)
   end if
  end if
  write(v,*)'BEGIN',c
  if(action/=1)then
   call emit('quantiles',reshape(model%quantiles_,[size(model%quantiles_)]))
   call emit('references',model%references_);call emit('metadata',real([model%n_quantiles_,model%n_features_in_],dp))
   if(query==0)then
    dense_q=q%to_dense();a=model%transform(dense_q);b=model%inverse_transform(a)
    call emit_dense('mapped',a);call emit_dense('inverse',b)
   else
    z=model%transform(q);back=model%inverse_transform(z)
    call emit_csc('mapped',z);call emit_csc('inverse',back)
   end if
  end if
  z=quantile_transform(x,axis,nq,model%output_distribution,ignore/=0,subsample,seed)
  call emit_csc('free',z)
  if(axis==1)then
   rows=quantile_transform_rows(x,nq,model%output_distribution,ignore/=0,subsample,seed)
   call emit_csr('rows',rows)
  end if
  call random_seed(get=after)
  call emit('preserved',real([merge(1,0,same(x,original_x)),merge(1,0,same(q,original_q)),merge(1,0,all(before==after))],dp))
  write(v,*)'END',c
 end do
contains
 logical function same(a,b)
  type(csc_matrix),intent(in)::a,b
  same=all(a%indptr==b%indptr).and.all(a%indices==b%indices).and. &
   all(transfer(a%data,[0_int64])==transfer(b%data,[0_int64]))
 end function
 subroutine read_csc(a)
  type(csc_matrix),intent(out)::a
  integer::nnz
  read(u,*)a%n_rows,a%n_cols,nnz;allocate(a%indptr(a%n_cols+1),a%indices(nnz),a%data(nnz))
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
