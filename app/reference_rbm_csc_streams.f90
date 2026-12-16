program reference_rbm_csc_streams
  use sklearn_rbm, only: bernoulli_rbm
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  use sklearn_common, only: dp
  use sklearn_csc,only:csc_matrix
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(bernoulli_rbm) :: model,initial
  type(csr_matrix) :: sparse
  type(csc_matrix)::columns,before_columns
  type(csr_matrix)::before_sparse
  type(legacy_random_state),target::rng,other
  integer(int64)::seed,bits
  integer::cache,selected,j
  real(dp)::normal,uniform
  integer :: layout,nz
  real(dp), allocatable :: x(:,:),values(:,:),scores(:)
  integer :: input,output,nops,op,n,p,i,k
  character(512) :: path
  character(32) :: prefix
  call get_command_argument(1,path); open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path); open(newunit=output,file=trim(path),status='replace')
  read(input,*) nops,seed,cache
  call seed_legacy_uint32(rng,seed);call other%seed(123)
  if(cache/=0)normal=rng%normal()
  do k=1,nops
    read(input,*) op,n,p,layout,selected
    read(input,*) model%n_components,model%batch_size,model%n_iter,model%random_state,model%learning_rate
    if(selected/=0)model%random_state=-1
    if(layout==2)then
      read(input,*)nz;columns%n_rows=n;columns%n_cols=p
      if(allocated(columns%data))deallocate(columns%data,columns%indices,columns%indptr)
      allocate(columns%indptr(p+1),columns%indices(nz),columns%data(nz))
      read(input,*)columns%indptr;read(input,*)columns%indices;read(input,*)columns%data;before_columns=columns
    else if(layout==1) then
      read(input,*) nz
      sparse%n_rows=n; sparse%n_cols=p
      if(allocated(sparse%data)) deallocate(sparse%data,sparse%indices,sparse%indptr)
      allocate(sparse%indptr(n+1),sparse%indices(nz),sparse%data(nz))
      read(input,*) sparse%indptr; read(input,*) sparse%indices; read(input,*) sparse%data;before_sparse=sparse
    else
      if(allocated(x)) deallocate(x)
      allocate(x(n,p))
      do i=1,n
        read(input,*) x(i,:)
      end do
    end if
    print '(a,i0)','rbm_stage ',k
    write(prefix,'(i0,a)') k,'_'
    if(layout==2)then
      select case(op)
      case(1);call model%fit(columns,random_state=active())
      case(2);call model%partial_fit(columns,random_state=active())
      case(3);values=model%fit_transform(columns,random_state=active());call matrix('result',values)
      case(4);values=model%transform(columns);call matrix('result',values)
      case(5);values=model%gibbs(columns,random_state=active());call matrix('result',values)
      case(6);scores=model%score_samples(columns,random_state=active());call vector('result',scores)
      end select
    else if(layout==1)then
      select case(op)
      case(1);call model%fit(sparse,random_state=active())
      case(2);call model%partial_fit(sparse,random_state=active())
      case(3);values=model%fit_transform(sparse,random_state=active());call matrix('result',values)
      case(4);values=model%transform(sparse);call matrix('result',values)
      case(5);values=model%gibbs(sparse,random_state=active());call matrix('result',values)
      case(6);scores=model%score_samples(sparse,random_state=active());call vector('result',scores)
      end select
    else
      select case(op)
      case(1);call model%fit(x,random_state=active())
      case(2);call model%partial_fit(x,random_state=active())
      case(3);values=model%fit_transform(x,random_state=active());call matrix('result',values)
      case(4);values=model%transform(x);call matrix('result',values)
      case(5);values=model%gibbs(x,random_state=active());call matrix('result',values)
      case(6);scores=model%score_samples(x,random_state=active());call vector('result',scores)
      end select
    end if
    if(layout==1)call vector('input_preserved',[real(merge(1,0,all(sparse%indptr==before_sparse%indptr).and. &
      all(sparse%indices==before_sparse%indices).and.all(transfer(sparse%data,[0_int64],size(sparse%data))==transfer(before_sparse%data,[0_int64],size(before_sparse%data)))),dp)])
    if(layout==2)call vector('input_preserved',[real(merge(1,0,all(columns%indptr==before_columns%indptr).and. &
      all(columns%indices==before_columns%indices).and.all(transfer(columns%data,[0_int64],size(columns%data))==transfer(before_columns%data,[0_int64],size(before_columns%data)))),dp)])
    call matrix('components',model%components_)
    call vector('hidden',model%intercept_hidden_); call vector('visible',model%intercept_visible_)
    call matrix('chain',model%h_samples_); call vector('features',[real(model%n_features_in_,dp)])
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
    if(selected==1)ptr=>rng
    if(selected==2)ptr=>other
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
