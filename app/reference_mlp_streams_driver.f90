program reference_mlp_streams_driver
  use sklearn_neural_network, only: mlp_classifier,mlp_regressor
  use sklearn_common, only: dp,require
  use sklearn_sparse, only: csr_matrix
  use sklearn_csc,only:csc_matrix
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(csr_matrix) :: sx,sq,sx_original,sq_original
  type(csc_matrix)::cx,cq,cx_original,cq_original
  type(legacy_random_state),target::rng,other
  integer(int64)::stream_seed,bits
  integer::selected,stream_cache,j
  real(dp)::normal,uniform,gaussian
  type(mlp_classifier) :: c
  type(mlp_regressor) :: r
  real(dp), allocatable :: x(:,:),q(:,:),y(:,:),qy(:,:),original(:,:)
  integer, allocatable :: hidden(:),declared(:)
  integer :: cases,k,n,p,kind,outputs,h,nq,epochs,batch,seed,shuf,patience,nest,warm,reset,op,nclasses,form,i,l
  integer :: sparse_train,sparse_query,early
  real(dp) :: eta,alpha,tol,momentum,power,beta1,beta2,eps,fraction
  character(16) :: solver,activation,rate
  character(64) :: name,mode
  call get_command_argument(1,mode)
  if(len_trim(mode)>0) then
    call rejection(trim(mode));error stop 'MLP target rejection unexpectedly returned'
  end if
  read(*,*) cases
  do k=1,cases
    read(*,*) n,p,kind,outputs,h,nq,epochs,batch,seed,shuf,patience,nest,warm,reset,op,nclasses,form,sparse_train,sparse_query,early,selected,stream_seed,stream_cache
    if(reset==1)then
      call seed_legacy_uint32(rng,stream_seed);call other%seed(123)
      if(stream_cache/=0)gaussian=rng%normal()
    end if
    if(selected/=0)seed=-1
    read(*,*) solver,activation,rate
    read(*,*) eta,alpha,tol,momentum,power,beta1,beta2,eps,fraction
    allocate(hidden(h),declared(nclasses),y(n,outputs),qy(nq,outputs))
    if(h>0) read(*,*) hidden
    if(nclasses>0) read(*,*) declared
    if(sparse_train==2) then
      call read_csc(cx,n,p);allocate(x(0,0))
    else if(sparse_train==1) then
      call read_csr(sx,n,p);allocate(x(0,0))
    else
      allocate(x(n,p))
      do i=1,n
        read(*,*) x(i,:)
      end do
    end if
    do i=1,n
      read(*,*) y(i,:)
    end do
    if(sparse_query==2) then
      call read_csc(cq,nq,p);allocate(q(0,0))
    else if(sparse_query==1) then
      call read_csr(sq,nq,p);allocate(q(0,0))
    else
      allocate(q(nq,p))
      do i=1,nq
        read(*,*) q(i,:)
      end do
    end if
    do i=1,nq
      read(*,*) qy(i,:)
    end do
    original=x;sx_original=sx;sq_original=sq;cx_original=cx;cq_original=cq
    write(*,'(a,1x,i0)') 'BEGIN',k
    if(kind==0) then
      if(reset==1) r=mlp_regressor()
      r%hidden_layer_sizes=hidden;r%max_iter=epochs;r%batch_size=batch;r%random_state=seed
      r%early_stopping=early==1;r%validation_fraction=fraction
      r%shuffle=shuf==1;r%nesterovs_momentum=nest==1;r%n_iter_no_change=patience;r%warm_start=warm==1
      r%solver=solver;r%activation=activation;r%learning_rate=rate
      r%learning_rate_init=eta;r%alpha=alpha;r%tol=tol;r%momentum=momentum
      r%power_t=power;r%beta_1=beta1;r%beta_2=beta2;r%epsilon=eps
      if(op==0) then
        if(form==0.and.outputs==1) then
          if(sparse_train==2) then
          call r%fit(cx,y(:,1),random_state=active())
          else if(sparse_train==1) then
          call r%fit(sx,y(:,1),random_state=active())
          else
          call r%fit(x,y(:,1),random_state=active())
          end if
        else
          if(sparse_train==2) then
          call r%fit(cx,y,random_state=active())
          else if(sparse_train==1) then
          call r%fit(sx,y,random_state=active())
          else
          call r%fit(x,y,random_state=active())
          end if
        end if
      else
        if(form==0.and.outputs==1) then
          if(sparse_train==2) then
          call r%partial_fit(cx,y(:,1),random_state=active())
          else if(sparse_train==1) then
          call r%partial_fit(sx,y(:,1),random_state=active())
          else
          call r%partial_fit(x,y(:,1),random_state=active())
          end if
        else
          if(sparse_train==2) then
          call r%partial_fit(cx,y,random_state=active())
          else if(sparse_train==1) then
          call r%partial_fit(sx,y,random_state=active())
          else
          call r%partial_fit(x,y,random_state=active())
          end if
        end if
      end if
      do l=1,size(r%layers_)
        write(name,'(a,i0)') 'weight_',l;call matrix(trim(name),r%layers_(l)%weights)
        write(name,'(a,i0)') 'bias_',l;call vector(trim(name),r%layers_(l)%bias)
        write(name,'(a,i0)') 'moment_',l;call matrix(trim(name),r%layers_(l)%m)
        write(name,'(a,i0)') 'variance_',l;call matrix(trim(name),r%layers_(l)%v)
        write(name,'(a,i0)') 'bias_moment_',l;call vector(trim(name),r%layers_(l)%mb)
        write(name,'(a,i0)') 'bias_variance_',l;call vector(trim(name),r%layers_(l)%vb)
      end do
      if(allocated(r%loss_curve_)) then
        call vector('loss_curve',r%loss_curve_)
        call vector('training_state',[r%best_loss_,real(r%no_improvement_count_,dp)])
      else
        call vector('loss_curve',[real(dp)::]);call vector('training_state',[real(dp)::])
      end if
      if(allocated(r%gradient_)) then
        call vector('gradient',r%gradient_)
      else
        call vector('gradient',[real(dp)::])
      end if
      if(.not.r%optimizer_ready_) then
        call vector('optimizer',[real(dp)::])
      else if(r%optimizer_kind_=='adam') then
        call vector('optimizer',[1._dp,r%optimizer_rate_,r%optimizer_eta0_,r%optimizer_beta1_, &
          r%optimizer_beta2_,r%optimizer_epsilon_,real(r%optimizer_step_,dp)])
      else
        call vector('optimizer',[2._dp,r%optimizer_rate_,r%optimizer_eta0_,r%optimizer_momentum_, &
          r%optimizer_power_,real(merge(1,0,r%optimizer_nesterov_),dp), &
          real(schedule(r%optimizer_schedule_),dp)])
      end if
      if(allocated(r%validation_scores_)) then
        call vector('validation_scores',r%validation_scores_)
      else
        call vector('validation_scores',[real(dp)::])
      end if
      call vector('best_validation_score',[r%best_validation_score_])
      if(allocated(r%training_indices_)) then
        call vector('training_indices',real(r%training_indices_,dp))
        call vector('validation_indices',real(r%validation_indices_,dp))
      else
        call vector('training_indices',[real(dp)::]);call vector('validation_indices',[real(dp)::])
      end if
      do l=1,size(r%best_layers_)
        write(name,'(a,i0)') 'best_weight_',l;call matrix(trim(name),r%best_layers_(l)%weights)
        write(name,'(a,i0)') 'best_bias_',l;call vector(trim(name),r%best_layers_(l)%bias)
      end do
      call vector('metadata',[real(r%n_iter_,dp),real(r%t_,dp),real(r%n_features_in_,dp), &
        real(r%n_outputs_,dp),real(r%n_layers_,dp),r%loss_,real(merge(1,0,r%multilabel_),dp)])
      if(sparse_query==2) then
      call matrix('prediction',r%predict_multioutput(cq));call vector('score',[r%score(cq,qy)])
      else if(sparse_query==1) then
      call matrix('prediction',r%predict_multioutput(sq));call vector('score',[r%score(sq,qy)])
      else
      call matrix('prediction',r%predict_multioutput(q));call vector('score',[r%score(q,qy)])
      end if
    else
      if(reset==1) c=mlp_classifier()
      c%hidden_layer_sizes=hidden;c%max_iter=epochs;c%batch_size=batch;c%random_state=seed
      c%early_stopping=early==1;c%validation_fraction=fraction
      c%shuffle=shuf==1;c%nesterovs_momentum=nest==1;c%n_iter_no_change=patience;c%warm_start=warm==1
      c%solver=solver;c%activation=activation;c%learning_rate=rate
      c%learning_rate_init=eta;c%alpha=alpha;c%tol=tol;c%momentum=momentum
      c%power_t=power;c%beta_1=beta1;c%beta_2=beta2;c%epsilon=eps
      if(op==0) then
        if(kind==1.and.form==0) then
          if(sparse_train==2) then
          call c%fit(cx,int(y(:,1)),random_state=active())
          else if(sparse_train==1) then
          call c%fit(sx,int(y(:,1)),random_state=active())
          else
          call c%fit(x,int(y(:,1)),random_state=active())
          end if
        else
          if(sparse_train==2) then
          call c%fit(cx,int(y),random_state=active())
          else if(sparse_train==1) then
          call c%fit(sx,int(y),random_state=active())
          else
          call c%fit(x,int(y),random_state=active())
          end if
        end if
      else
        if(kind==1.and.form==0) then
          if(nclasses>0) then
            if(sparse_train==2) then
            call c%partial_fit(cx,int(y(:,1)),declared,random_state=active())
            else if(sparse_train==1) then
            call c%partial_fit(sx,int(y(:,1)),declared,random_state=active())
            else
            call c%partial_fit(x,int(y(:,1)),declared,random_state=active())
            end if
          else
            if(sparse_train==2) then
            call c%partial_fit(cx,int(y(:,1)),random_state=active())
            else if(sparse_train==1) then
            call c%partial_fit(sx,int(y(:,1)),random_state=active())
            else
            call c%partial_fit(x,int(y(:,1)),random_state=active())
            end if
          end if
        else
          if(nclasses>0) then
            if(sparse_train==2) then
            call c%partial_fit(cx,int(y),declared,random_state=active())
            else if(sparse_train==1) then
            call c%partial_fit(sx,int(y),declared,random_state=active())
            else
            call c%partial_fit(x,int(y),declared,random_state=active())
            end if
          else
            if(sparse_train==2) then
            call c%partial_fit(cx,int(y),random_state=active())
            else if(sparse_train==1) then
            call c%partial_fit(sx,int(y),random_state=active())
            else
            call c%partial_fit(x,int(y),random_state=active())
            end if
          end if
        end if
      end if
      do l=1,size(c%layers_)
        write(name,'(a,i0)') 'weight_',l;call matrix(trim(name),c%layers_(l)%weights)
        write(name,'(a,i0)') 'bias_',l;call vector(trim(name),c%layers_(l)%bias)
        write(name,'(a,i0)') 'moment_',l;call matrix(trim(name),c%layers_(l)%m)
        write(name,'(a,i0)') 'variance_',l;call matrix(trim(name),c%layers_(l)%v)
        write(name,'(a,i0)') 'bias_moment_',l;call vector(trim(name),c%layers_(l)%mb)
        write(name,'(a,i0)') 'bias_variance_',l;call vector(trim(name),c%layers_(l)%vb)
      end do
      if(allocated(c%loss_curve_)) then
        call vector('loss_curve',c%loss_curve_)
        call vector('training_state',[c%best_loss_,real(c%no_improvement_count_,dp)])
      else
        call vector('loss_curve',[real(dp)::]);call vector('training_state',[real(dp)::])
      end if
      if(allocated(c%gradient_)) then
        call vector('gradient',c%gradient_)
      else
        call vector('gradient',[real(dp)::])
      end if
      if(.not.c%optimizer_ready_) then
        call vector('optimizer',[real(dp)::])
      else if(c%optimizer_kind_=='adam') then
        call vector('optimizer',[1._dp,c%optimizer_rate_,c%optimizer_eta0_,c%optimizer_beta1_, &
          c%optimizer_beta2_,c%optimizer_epsilon_,real(c%optimizer_step_,dp)])
      else
        call vector('optimizer',[2._dp,c%optimizer_rate_,c%optimizer_eta0_,c%optimizer_momentum_, &
          c%optimizer_power_,real(merge(1,0,c%optimizer_nesterov_),dp), &
          real(schedule(c%optimizer_schedule_),dp)])
      end if
      if(allocated(c%validation_scores_)) then
        call vector('validation_scores',c%validation_scores_)
      else
        call vector('validation_scores',[real(dp)::])
      end if
      call vector('best_validation_score',[c%best_validation_score_])
      if(allocated(c%training_indices_)) then
        call vector('training_indices',real(c%training_indices_,dp))
        call vector('validation_indices',real(c%validation_indices_,dp))
      else
        call vector('training_indices',[real(dp)::]);call vector('validation_indices',[real(dp)::])
      end if
      do l=1,size(c%best_layers_)
        write(name,'(a,i0)') 'best_weight_',l;call matrix(trim(name),c%best_layers_(l)%weights)
        write(name,'(a,i0)') 'best_bias_',l;call vector(trim(name),c%best_layers_(l)%bias)
      end do
      call vector('metadata',[real(c%n_iter_,dp),real(c%t_,dp),real(c%n_features_in_,dp), &
        real(c%n_outputs_,dp),real(c%n_layers_,dp),c%loss_,real(merge(1,0,c%multilabel_),dp)])
      if(sparse_query==2) then
      call matrix('probability',c%predict_proba(cq));call matrix('log_probability',c%predict_log_proba(cq))
      if(c%multilabel_) then
        call matrix('prediction',real(c%predict_indicator(cq),dp))
      else
        call matrix('prediction',reshape(real(c%predict(cq),dp),[nq,1]))
      end if
      call vector('classes',real(c%classes_,dp));call vector('score',[c%score(cq,int(qy))])
      else if(sparse_query==1) then
      call matrix('probability',c%predict_proba(sq));call matrix('log_probability',c%predict_log_proba(sq))
      if(c%multilabel_) then
        call matrix('prediction',real(c%predict_indicator(sq),dp))
      else
        call matrix('prediction',reshape(real(c%predict(sq),dp),[nq,1]))
      end if
      call vector('classes',real(c%classes_,dp));call vector('score',[c%score(sq,int(qy))])
      else
      call matrix('probability',c%predict_proba(q));call matrix('log_probability',c%predict_log_proba(q))
      if(c%multilabel_) then
        call matrix('prediction',real(c%predict_indicator(q),dp))
      else
        call matrix('prediction',reshape(real(c%predict(q),dp),[nq,1]))
      end if
      call vector('classes',real(c%classes_,dp));call vector('score',[c%score(q,int(qy))])
      end if
    end if
    call require(all(x==original),'MLP changed its input')
    if(sparse_train==1) call unchanged(sx,sx_original)
    if(sparse_query==1) call unchanged(sq,sq_original)
    if(sparse_train==2)call unchanged_csc(cx,cx_original)
    if(sparse_query==2)call unchanged_csc(cq,cq_original)
    do j=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32();call vector('rng_tail_'//achar(48+j),[normal,uniform,real(bits,dp)])
      normal=other%normal();uniform=other%uniform();bits=other%raw_uint32();call vector('other_tail_'//achar(48+j),[normal,uniform,real(bits,dp)])
    end do
    write(*,'(a)') 'END';flush(6)
    deallocate(hidden,declared,x,q,y,qy)
  end do
contains
  function active()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>null()
    if(selected==1)ptr=>rng
    if(selected==2)ptr=>other
  end function
  subroutine vector(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:)
    write(*,'(a,1x,*(es25.16e3,1x))') trim(name),a
  end subroutine
  subroutine matrix(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  integer function schedule(name) result(value)
    character(*), intent(in) :: name
    value=0
    if(name=='invscaling') value=1
    if(name=='adaptive') value=2
  end function
  subroutine read_csc(a,n,p)
    type(csc_matrix), intent(out) :: a
    integer, intent(in) :: n,p
    integer :: nnz
    read(*,*) nnz
    a%n_rows=n;a%n_cols=p;allocate(a%indptr(p+1),a%indices(nnz),a%data(nnz))
    read(*,*) a%indptr
    if(nnz>0) then
      read(*,*) a%indices;read(*,*) a%data
    end if
  end subroutine
  subroutine read_csr(a,n,p)
    type(csr_matrix), intent(out) :: a
    integer, intent(in) :: n,p
    integer :: nnz
    read(*,*) nnz
    a%n_rows=n;a%n_cols=p;allocate(a%indptr(n+1),a%indices(nnz),a%data(nnz))
    read(*,*) a%indptr
    if(nnz>0) then
      read(*,*) a%indices;read(*,*) a%data
    end if
  end subroutine
  subroutine unchanged_csc(a,b)
    type(csc_matrix), intent(in) :: a,b
    call require(a%n_rows==b%n_rows.and.a%n_cols==b%n_cols,'MLP changed CSC shape')
    call require(all(a%indptr==b%indptr).and.all(a%indices==b%indices).and.all(a%data==b%data), &
      'MLP changed CSC storage')
  end subroutine
  subroutine unchanged(a,b)
    type(csr_matrix), intent(in) :: a,b
    call require(a%n_rows==b%n_rows.and.a%n_cols==b%n_cols,'MLP changed CSR shape')
    call require(all(a%indptr==b%indptr).and.all(a%indices==b%indices).and.all(a%data==b%data), &
      'MLP changed CSR storage')
  end subroutine
  subroutine rejection(mode)
    use sklearn_sparse, only: csr_from_dense
    use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
    character(*), intent(in) :: mode
    type(csr_matrix) :: a,b
    real(dp) :: dense(4,2),target(4),nan
    real(dp),allocatable :: prediction(:),probability(:,:)
    integer,allocatable :: labels(:)
    dense=1;target=[0._dp,1._dp,2._dp,3._dp];a=csr_from_dense(dense);b=a
    r%hidden_layer_sizes=[integer::];r%max_iter=1;c%hidden_layer_sizes=[integer::];c%max_iter=1
    nan=ieee_value(0._dp,ieee_quiet_nan)
    select case(mode)
    case('unallocated');deallocate(a%data);call r%fit(a,target)
    case('pointer_length');a%indptr=[1,9];call r%fit(a,target)
    case('pointer_end');a%indptr(5)=8;call r%fit(a,target)
    case('pointer_order');a%indptr(3)=1;call r%fit(a,target)
    case('column');a%indices(1)=0;call r%fit(a,target)
    case('data_length');a%indices=a%indices(:7);call r%fit(a,target)
    case('nan');a%data(1)=nan;call r%fit(a,target)
    case('empty_rows');a%n_rows=0;a%indptr=[1];a%indices=[integer::];a%data=[real(dp)::];call r%fit(a,target(:0))
    case('empty_columns');a%n_cols=0;a%indptr=1;a%indices=[integer::];a%data=[real(dp)::];call r%fit(a,target)
    case('sample_count');call r%fit(a,target(:3))
    case('class_count');call c%fit(a,[0,1,0])
    case('warm_width');call r%fit(a,target);r%warm_start=.true.;b%n_cols=3;call r%fit(b,target)
    case('partial_width');call r%partial_fit(a,target);b%n_cols=3;call r%partial_fit(b,target)
    case('query_width');call r%fit(a,target);b%n_cols=3;prediction=r%predict(b)
    case('query_nan');call c%fit(a,[0,1,0,1]);b%data(1)=nan;probability=c%predict_proba(b)
    case('unfitted');labels=c%predict(a)
    case('partial_early');r%early_stopping=.true.;call r%partial_fit(a,target)
    case default;error stop 'unknown MLP sparse rejection'
    end select
  end subroutine
end program
