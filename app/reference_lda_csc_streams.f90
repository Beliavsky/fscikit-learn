program reference_lda_csc_streams
  use sklearn_lda, only: latent_dirichlet_allocation
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  use sklearn_common, only: dp
  use sklearn_csc,only:csc_matrix
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(latent_dirichlet_allocation) :: model
  type(csr_matrix) :: sparse
  type(csr_matrix)::before
  type(csc_matrix)::columns,before_columns
  type(legacy_random_state),target::rng,other
  integer(int64)::seed,bits
  integer::kind,borrowed,cache,switch,j
  real(dp)::normal,uniform
  real(dp), allocatable :: x(:,:),values(:,:)
  real(dp) :: scalar
  integer :: input,output,nops,op,n,p,i,k,nz
  character(512) :: path
  character(32) :: prefix
  call get_command_argument(1,path); open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path); open(newunit=output,file=trim(path),status='replace')
  read(input,*) nops,seed,borrowed,cache,switch
  call seed_legacy_uint32(rng,seed);call other%seed(123)
  if(cache/=0)normal=rng%normal()
  do k=1,nops
    read(input,*) op,n,p,kind
    read(input,*) model%n_components,model%max_iter,model%batch_size,model%evaluate_every, &
      model%max_doc_update_iter,model%random_state
    read(input,*) model%doc_topic_prior,model%topic_word_prior,model%learning_decay,model%learning_offset, &
      model%total_samples,model%perp_tol,model%mean_change_tol
    read(input,*) model%learning_method
    model%random_state=7
    if(borrowed/=0)model%random_state=-1
    if(kind==2)then
      read(input,*)nz;columns%n_rows=n;columns%n_cols=p
      if(allocated(columns%data))deallocate(columns%data,columns%indices,columns%indptr)
      allocate(columns%indptr(p+1),columns%indices(nz),columns%data(nz))
      read(input,*)columns%indptr;read(input,*)columns%indices;read(input,*)columns%data;before_columns=columns
    else if(kind==1) then
      read(input,*) nz
      sparse%n_rows=n; sparse%n_cols=p
      if(allocated(sparse%data)) deallocate(sparse%data,sparse%indices,sparse%indptr)
      allocate(sparse%indptr(n+1),sparse%indices(nz),sparse%data(nz))
      read(input,*) sparse%indptr
      read(input,*) sparse%indices
      read(input,*) sparse%data;before=sparse
    else
      if(allocated(x)) deallocate(x)
      allocate(x(n,p))
      do i=1,n
        read(input,*) x(i,:)
      end do
    end if
    print '(a,i0)','lda_stage ',k
    write(prefix,'(i0,a)') k,'_'
    if(kind==2)then
    select case(op)
    case(1); call model%fit(columns,random_state=active())
    case(2); call model%partial_fit(columns,random_state=partial_stream())
    case(3); values=model%fit_transform(columns,random_state=active()); call matrix('result',values)
    case(4); values=model%transform(columns); call matrix('result',values)
    case(5); values=model%transform(columns,normalize=.false.); call matrix('result',values)
    case(6); scalar=model%score(columns); call vector('result',[scalar])
    case(7); scalar=model%perplexity(columns); call vector('result',[scalar])
    case(8); scalar=model%perplexity(columns,sub_sampling=.true.); call vector('result',[scalar])
    case(9); values=model%fit_transform(columns,normalize=.false.,random_state=active()); call matrix('result',values)
    end select

    else if(kind==1)then
    select case(op)
    case(1); call model%fit(sparse,random_state=active())
    case(2); call model%partial_fit(sparse,random_state=partial_stream())
    case(3); values=model%fit_transform(sparse,random_state=active()); call matrix('result',values)
    case(4); values=model%transform(sparse); call matrix('result',values)
    case(5); values=model%transform(sparse,normalize=.false.); call matrix('result',values)
    case(6); scalar=model%score(sparse); call vector('result',[scalar])
    case(7); scalar=model%perplexity(sparse); call vector('result',[scalar])
    case(8); scalar=model%perplexity(sparse,sub_sampling=.true.); call vector('result',[scalar])
    case(9); values=model%fit_transform(sparse,normalize=.false.,random_state=active()); call matrix('result',values)
    end select
    else
    select case(op)
    case(1); call model%fit(x,random_state=active())
    case(2); call model%partial_fit(x,random_state=partial_stream())
    case(3); values=model%fit_transform(x,random_state=active()); call matrix('result',values)
    case(4); values=model%transform(x); call matrix('result',values)
    case(5); values=model%transform(x,normalize=.false.); call matrix('result',values)
    case(6); scalar=model%score(x); call vector('result',[scalar])
    case(7); scalar=model%perplexity(x); call vector('result',[scalar])
    case(8); scalar=model%perplexity(x,sub_sampling=.true.); call vector('result',[scalar])
    case(9); values=model%fit_transform(x,normalize=.false.,random_state=active()); call matrix('result',values)
    end select
    end if
    if(kind==1)call vector('input_preserved',[real(merge(1,0,all(sparse%indptr==before%indptr).and. &
      all(sparse%indices==before%indices).and.all(transfer(sparse%data,[0_int64],size(sparse%data))==transfer(before%data,[0_int64],size(before%data)))),dp)])
    if(kind==2)call vector('input_preserved',[real(merge(1,0,all(columns%indptr==before_columns%indptr).and. &
      all(columns%indices==before_columns%indices).and.all(transfer(columns%data,[0_int64],size(columns%data))==transfer(before_columns%data,[0_int64],size(before_columns%data)))),dp)])
    call matrix('components',model%components_); call matrix('exp_components',model%exp_dirichlet_component_)
    call vector('meta',[real(model%n_features_in_,dp),real(model%n_iter_,dp),real(model%n_batch_iter_,dp)])
    call vector('priors',[model%doc_topic_prior_,model%topic_word_prior_]); call vector('bound',[model%bound_])
    do j=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32();call vector('tail'//achar(48+j),[normal,uniform,real(bits,dp)])
      normal=other%normal();uniform=other%uniform();bits=other%raw_uint32();call vector('other'//achar(48+j),[normal,uniform,real(bits,dp)])
    end do
  end do
  close(input); close(output)
contains
  function active()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>null()
    if(borrowed/=0)then
      ptr=>rng
      if(switch==1.and.k>1)ptr=>other
    end if
  end function
  function partial_stream()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>active()
    if(switch==2.and.k>1)nullify(ptr)
  end function
  subroutine matrix(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:)
    write(output,'(a,1x,*(es25.16e3,1x))') trim(prefix)//name,a
  end subroutine
end program
