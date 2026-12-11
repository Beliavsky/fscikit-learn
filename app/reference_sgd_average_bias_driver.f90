program reference_sgd_average_bias_driver
  use sklearn_common,only:dp
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(sgd_regressor)::r
  type(sgd_classifier)::c
  type(csr_matrix)::sx,original
  real(dp),allocatable::x(:,:),y(:),w(:),prediction(:),class_weights(:),cw_input(:),decision(:,:)
  integer,allocatable::labels(:)
  integer::cases,case_id,n,p,family,sparse,seed,average,shuffle,bias,repeats,step,early,weight_mode
  character(32)::loss,penalty,rate
  real(dp)::alpha,eta,tol,fraction,initial_bias
  integer::limit,patience,workflow,fmt
  read(*,*)cases
  do case_id=1,cases
    read(*,*)n,p,family,sparse,seed,average,shuffle,bias,repeats,early,weight_mode,loss,penalty,rate,alpha,eta,tol,fraction,limit,patience,workflow,initial_bias
    allocate(x(n,p),y(n),w(n),labels(n));read(*,*)x;read(*,*)y;read(*,*)w
    if(weight_mode==2)then
      allocate(cw_input(family));read(*,*)cw_input
    end if
    labels=0
    if(family/=0)labels=nint(y)
    sx=csr_from_dense(x);original=sx
    r=sgd_regressor();c=sgd_classifier()
    r%loss=loss;r%penalty=penalty;r%learning_rate=rate;r%alpha=alpha;r%eta0=eta;r%tol=tol
    r%validation_fraction=fraction;r%max_iter=limit;r%n_iter_no_change=patience
    r%early_stopping=early/=0;r%random_state=seed;r%average=average;r%shuffle=shuffle/=0;r%fit_intercept=bias/=0
    r%warm_start=workflow==5
    c%power_t=.25_dp;c%loss=loss;c%penalty=penalty;c%learning_rate=rate;c%alpha=alpha;c%eta0=eta;c%tol=tol
    c%validation_fraction=fraction;c%max_iter=limit;c%n_iter_no_change=patience
    c%early_stopping=early/=0;c%random_state=seed;c%average=average;c%shuffle=shuffle/=0;c%fit_intercept=bias/=0
    c%warm_start=workflow==5;c%class_weight_balanced=weight_mode==1
    class_weights=[.5_dp,2._dp,1.3_dp]
    if(weight_mode==2)then
      class_weights=cw_input;deallocate(cw_input)
    else
      if(allocated(class_weights))deallocate(class_weights)
    end if
    print *,'BEGIN',case_id
    do step=1,repeats
      fmt=sparse;if(sparse==2)fmt=mod(step+1,2)
      r%early_stopping=early/=0.and..not.partial_step();c%early_stopping=r%early_stopping
      if(family==0)then
        if(fmt==0)then
          call r%fit(x,y,w);prediction=r%predict(x)
        else
          call r%fit(sx,y,w);prediction=r%predict(sx)
        end if
        call emit('coef',r%coef_);call emit('intercept',[r%intercept_])
        call emit('iterations',[real(r%n_iter_,dp)]);call emit('t',[r%t_])
        call emit('mask',real(merge(1,0,r%validation_mask_),dp))
      else
        if(fmt==0)then
          if(partial_step())then
            call c%partial_fit(x,labels,classes=known_classes(),sample_weight=w,class_weight=class_weights)
          else if(step==1.and.initial_bias/=0)then
            call c%fit(x,labels,w,class_weight=class_weights,intercept_init=spread(initial_bias,1,merge(1,family,family==2)))
          else
            call c%fit(x,labels,w,class_weight=class_weights)
          end if
          prediction=real(c%predict(x),dp)
        else
          if(partial_step())then
            call c%partial_fit(sx,labels,classes=known_classes(),sample_weight=w,class_weight=class_weights)
          else if(step==1.and.initial_bias/=0)then
            call c%fit(sx,labels,w,class_weight=class_weights,intercept_init=spread(initial_bias,1,merge(1,family,family==2)))
          else
            call c%fit(sx,labels,w,class_weight=class_weights)
          end if
          prediction=real(c%predict(sx),dp)
        end if
        decision=c%decision_function(x);call emit('scores',reshape(decision,[size(decision)]))
        call emit('classes',real(c%classes_,dp));call emit('features',[real(c%n_features_in_,dp)])
        call emit('preserved',[real(merge(1,0,all(sx%data==original%data).and.all(sx%indptr==original%indptr).and.all(sx%indices==original%indices)),dp)])
        call emit('coef',reshape(c%coef_,[size(c%coef_)]));call emit('intercept',c%intercept_)
        call emit('iterations',[real(c%n_iter_,dp)]);call emit('t',[c%t_])
        call emit('mask',real(merge(1,0,c%validation_mask_),dp))
      end if
      call emit('prediction',prediction)
      print *,'STEP'
    end do
    print *,'END'
    deallocate(x,y,w,labels)
  end do
contains
  logical function partial_step()result(partial)
    select case(workflow)
    case(2);partial=.true.
    case(3);partial=step>1
    case(4);partial=mod(step,2)==1
    case(5);partial=mod(step,2)==0
    case default;partial=.false.
    end select
  end function
  function known_classes()result(values)
    integer::values(family),labels_all(3)=[-5,7,21]
    values=labels_all(:family)
  end function
  subroutine emit(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:)
    print *,name,size(values)
    print '( *(es25.16e3,1x))',values
  end subroutine
end program
