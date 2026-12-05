! sklearn 1.6.1 _sag.py, _sag_fast.pyx.tp and _loss/_loss.pyx.tp (BSD).
! Native typed dense/CSR storage and state adapters are MIT; retained notices apply.
module sklearn_logistic_sag
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_kernel_dispatch,only:kernel_dense_norm_squared
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::logistic_sag_state,logistic_sag_solve
  ! Source warm_start_mem arrays, stored class-major within each feature/row.
  ! Coefficients and intercepts are carried separately by the caller's point.
  type::logistic_sag_state
    real(dp),allocatable::sum_gradient(:,:),gradient_memory(:,:),intercept_sum_gradient(:)
    integer,allocatable::seen(:)
    integer::num_seen=0
  end type
contains
  subroutine logistic_sag_solve(point,target,weight,alpha,beta,tol,max_iter,saga,rng,state,n_iter,converged,dense,sparse,max_squared_sum)
    real(dp),intent(inout)::point(:,:)
    integer,intent(in)::target(:),max_iter
    real(dp),intent(in)::weight(:),alpha,beta,tol
    logical,intent(in)::saga
    type(legacy_random_state),intent(inout)::rng
    type(logistic_sag_state),intent(inout)::state
    integer,intent(out)::n_iter
    logical,intent(out)::converged
    real(dp),optional,intent(in)::dense(:,:),max_squared_sum
    type(csr_matrix),optional,intent(in)::sparse
    real(dp),allocatable::previous(:,:),cumulative(:),prox_cumulative(:),values(:)
    integer,allocatable::hist(:),columns(:)
    real(dp)::prediction(size(point,1)),gradient(size(point,1)),bias(size(point,1))
    real(dp)::maxnorm,row_norm,alpha_scaled,beta_scaled,lipschitz,step,scale_update,wscale,decay
    real(dp)::value,correction,max_change,max_weight,largest,total,tmp
    integer::n,p,c,epoch,it,row,k,j,a,first,last,nnz
    integer(int64)::dataset_seed
    logical::fit_intercept,prox,stopped,halting(size(ieee_all)),raised(size(ieee_all))
    call require(present(dense).neqv.present(sparse),'logistic SAG requires exactly one design matrix')
    n=size(target);p=0;c=size(point,1)
    if(present(dense))then
      p=size(dense,2);call require(size(dense,1)==n,'logistic SAG dense row mismatch')
    else
      p=sparse%n_cols;call require(sparse%n_rows==n,'logistic SAG CSR row mismatch')
    end if
    call require(n>0.and.p>0.and.c>0.and.size(weight)==n,'invalid logistic SAG dimensions')
    call require(size(point,2)==p.or.size(point,2)==p+1,'logistic SAG point feature mismatch')
    call require(int(c,int64)*max(n,p)<=huge(n),'logistic SAG state exceeds integer capacity')
    call require(tol>=0.and.max_iter>=0,'invalid logistic SAG iteration controls')
    call require(all(target>=0),'negative logistic SAG target')
    if(c==1)then
      call require(all(target<=1),'binary logistic SAG target must be zero/one')
    else
      call require(all(target<c),'multinomial logistic SAG target exceeds class count')
    end if
    fit_intercept=size(point,2)>p
    call glm_suspend_ieee(halting,raised)
    alpha_scaled=alpha/n;beta_scaled=beta/n
    maxnorm=0
    if(present(max_squared_sum))then
      maxnorm=max_squared_sum
    else
      do row=1,n
        if(present(dense))then
          row_norm=kernel_dense_norm_squared(dense(row,:))
        else
          row_norm=0
          do k=sparse%indptr(row),sparse%indptr(row+1)-1
            row_norm=row_norm+sparse%data(k)*sparse%data(k)
          end do
        end if
        maxnorm=max(maxnorm,row_norm)
      end do
    end if
    lipschitz=.25_dp*(maxnorm+merge(1,0,fit_intercept))+alpha_scaled
    call require(lipschitz/=0,'logistic SAG step has zero Lipschitz constant')
    if(saga)then
      step=1/(2*lipschitz+min(2*n*alpha_scaled,lipschitz))
    else
      step=1/lipschitz
    end if
    call require(step*alpha_scaled/=1,'logistic SAG does not support step times penalty equal to one')
    scale_update=1-step*alpha_scaled;prox=beta_scaled>0.and.saga
    if(.not.allocated(state%sum_gradient))then
      allocate(state%sum_gradient(c,p),state%gradient_memory(c,n),state%intercept_sum_gradient(c),state%seen(n))
      state%sum_gradient=0;state%gradient_memory=0;state%intercept_sum_gradient=0;state%seen=0;state%num_seen=0
    else
      call require(all(shape(state%sum_gradient)==[c,p]).and.all(shape(state%gradient_memory)==[c,n]),'logistic SAG warm memory shape mismatch')
      call require(size(state%intercept_sum_gradient)==c.and.size(state%seen)==n,'logistic SAG warm intercept/seen shape mismatch')
    end if
    allocate(previous(c,p),cumulative(n),prox_cumulative(n),hist(p));previous=0;hist=0;cumulative=0;prox_cumulative=0
    bias=0;if(fit_intercept)bias=point(:,p+1)
    wscale=1;decay=1;if(present(sparse))decay=.01_dp
    ! make_dataset draws randint(1, INT_MAX), then uses our_rand_r/xorshift.
    dataset_seed=int(rng%integer_index(2147483646),int64)
    if(present(dense))then
      allocate(columns(p),values(p));columns=[(j,j=1,p)]
    end if
    stopped=.false.;n_iter=1
    do epoch=1,max_iter
      do it=0,n-1
        if(dataset_seed==0)dataset_seed=1
        dataset_seed=iand(ieor(dataset_seed,ishft(dataset_seed,13)),4294967295_int64)
        dataset_seed=ieor(dataset_seed,ishft(dataset_seed,-17))
        dataset_seed=iand(ieor(dataset_seed,ishft(dataset_seed,5)),4294967295_int64)
        row=int(modulo(iand(dataset_seed,2147483647_int64),int(n,int64)))+1
        if(present(dense))then
          values=dense(row,:)
        else
          first=sparse%indptr(row);last=sparse%indptr(row+1)-1
          columns=sparse%indices(first:last);values=sparse%data(first:last)
        end if
        nnz=size(columns)
        if(state%seen(row)==0)then
          state%num_seen=state%num_seen+1;state%seen(row)=1
        end if
        if(it>0)call lagged_update(it,.false.)
        do a=1,c
          value=0
          do k=1,nnz
            value=value+point(a,columns(k))*values(k)
          end do
          prediction(a)=wscale*value+bias(a)
        end do
        if(c==1)then
          if(prediction(1)>-37)then
            tmp=exp(-prediction(1))
            gradient(1)=((1-real(target(row),dp))-real(target(row),dp)*tmp)/(1+tmp)
          else
            gradient(1)=exp(prediction(1))-real(target(row),dp)
          end if
          gradient(1)=gradient(1)*weight(row)
        else
          largest=prediction(1)
          do a=2,c
            if(largest<prediction(a))largest=prediction(a)
          end do
          total=0
          do a=1,c
            gradient(a)=exp(prediction(a)-largest);total=total+gradient(a)
          end do
          do a=1,c
            gradient(a)=gradient(a)/total
            gradient(a)=(gradient(a)-merge(1._dp,0._dp,target(row)==a-1))*weight(row)
          end do
        end if
        wscale=wscale*scale_update
        do k=1,nnz
          j=columns(k)
          do a=1,c
            correction=values(k)*(gradient(a)-state%gradient_memory(a,row))
            if(saga)point(a,j)=point(a,j)-(correction*step*(1-1._dp/state%num_seen)/wscale)
            state%sum_gradient(a,j)=state%sum_gradient(a,j)+correction
          end do
        end do
        if(fit_intercept)then
          do a=1,c
            correction=gradient(a)-state%gradient_memory(a,row)
            state%intercept_sum_gradient(a)=state%intercept_sum_gradient(a)+correction
            correction=correction*step*(1-1._dp/state%num_seen)
            if(saga)then
              bias(a)=bias(a)-(step*state%intercept_sum_gradient(a)/state%num_seen*decay+correction)
            else
              bias(a)=bias(a)-(step*state%intercept_sum_gradient(a)/state%num_seen*decay)
            end if
            call require(ieee_is_finite(bias(a)),'logistic SAG nonfinite intercept')
          end do
        end if
        state%gradient_memory(:,row)=gradient
        if(it==0)then
          cumulative(1)=step/(wscale*state%num_seen)
          if(prox)prox_cumulative(1)=step*beta_scaled/wscale
        else
          cumulative(it+1)=cumulative(it)+step/(wscale*state%num_seen)
          if(prox)prox_cumulative(it+1)=prox_cumulative(it)+step*beta_scaled/wscale
        end if
        if(wscale<1.e-9_dp)call reset_scale(it+1)
      end do
      call reset_scale(n)
      max_change=0;max_weight=0
      do j=1,p
        do a=1,c
          max_weight=fmax_source(max_weight,abs(point(a,j)))
          max_change=fmax_source(max_change,abs(point(a,j)-previous(a,j)))
          previous(a,j)=point(a,j)
        end do
      end do
      n_iter=epoch
      if(max_weight/=0)then
        stopped=max_change/max_weight<=tol
      else
        stopped=max_change==0
      end if
      if(stopped)exit
    end do
    if(fit_intercept)point(:,p+1)=bias
    ! Source reports one epoch for max_iter=0 and warns only at equality.
    converged=n_iter/=max_iter
    call glm_restore_ieee(halting,raised)
  contains
    subroutine reset_scale(sample_count)
      integer,intent(in)::sample_count
      call lagged_update(sample_count,.true.)
      wscale=1
    end subroutine
    subroutine lagged_update(sample_count,reset)
      integer,intent(in)::sample_count
      logical,intent(in)::reset
      real(dp)::cum,shrink,grad_step,prox_step
      integer::feature,index,channel,entry,back,last_update,count_features
      count_features=nnz;if(reset)count_features=p
      do entry=1,count_features
        feature=entry;if(.not.reset)feature=columns(entry)
        cum=cumulative(sample_count);shrink=0
        if(prox)shrink=prox_cumulative(sample_count)
        if(hist(feature)/=0)then
          cum=cum-cumulative(hist(feature))
          if(prox)shrink=shrink-prox_cumulative(hist(feature))
        end if
        do channel=1,c
          if(.not.prox)then
            point(channel,feature)=point(channel,feature)-cum*state%sum_gradient(channel,feature)
          else if(abs(state%sum_gradient(channel,feature)*cum)<shrink)then
            point(channel,feature)=point(channel,feature)-cum*state%sum_gradient(channel,feature)
            point(channel,feature)=soft_threshold(point(channel,feature),shrink)
          else
            last_update=hist(feature)
            if(last_update==-1)last_update=sample_count-1
            do back=sample_count,last_update+1,-1
              if(back>1)then
                grad_step=cumulative(back)-cumulative(back-1)
                prox_step=prox_cumulative(back)-prox_cumulative(back-1)
              else
                grad_step=cumulative(back);prox_step=prox_cumulative(back)
              end if
              point(channel,feature)=point(channel,feature)-state%sum_gradient(channel,feature)*grad_step
              point(channel,feature)=soft_threshold(point(channel,feature),prox_step)
            end do
          end if
          if(reset)then
            point(channel,feature)=point(channel,feature)*wscale
            call require(ieee_is_finite(point(channel,feature)),'logistic SAG nonfinite coefficient')
          end if
        end do
        if(reset)then
          hist(feature)=modulo(sample_count,n)
        else
          hist(feature)=sample_count
        end if
      end do
      if(reset)then
        cumulative(sample_count)=0
        if(prox)prox_cumulative(sample_count)=0
      end if
    end subroutine
  end subroutine
  elemental real(dp)function fmax_source(x,y)result(value)
    real(dp),intent(in)::x,y
    if(ieee_is_nan(x))then
      value=y
    else if(ieee_is_nan(y))then
      value=x
    else
      value=max(x,y)
    end if
  end function
  elemental real(dp)function soft_threshold(x,shrink)result(value)
    real(dp),intent(in)::x,shrink
    value=fmax_source(x-shrink,0._dp)-fmax_source(-x-shrink,0._dp)
  end function
end module
