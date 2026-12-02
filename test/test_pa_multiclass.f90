program test_pa_multiclass
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:passive_aggressive_classifier
  use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier
  use sklearn_sgd_clone,only:clone_pa_parameters
  implicit none
  type(passive_aggressive_classifier)::base,reference
  type(one_vs_rest_classifier)::ovr
  type(one_vs_one_classifier)::ovo
  real(dp)::x(18,3),before(1,3)
  real(dp),allocatable::response(:,:),expected(:,:)
  integer::y(18),binary(18),i,j,setting,loss_index
  integer,parameter::labels(3)=[-2,5,12],averages(4)=[0,1,3,100]
  do i=1,18
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,5),dp)/3]
    y(i)=labels(mod(i,3)+1)
  end do
  do loss_index=0,1
    do setting=1,4
      base=passive_aggressive_classifier()
      base%c=.7_dp;base%shuffle=.false.;base%max_iter=4;base%tol=-1
      base%average=averages(setting);base%warm_start=.true.
      if(loss_index==1)base%loss='squared_hinge'
      binary=merge(1,0,y==labels(1));call base%fit(x,binary)
      before=base%coef_
      ovr=one_vs_rest_classifier();ovo=one_vs_one_classifier()
      call ovr%partial_fit(x(:6,:),y(:6),base,labels)
      call ovr%partial_fit(x(7:,:),y(7:))
      call ovo%partial_fit(x(:6,:),y(:6),base,labels)
      call ovo%partial_fit(x(7:,:),y(7:))
      response=ovr%decision_function(x)
      do j=1,3
        reference=clone_pa_parameters(base)
        binary=merge(1,0,y==labels(j))
        call reference%partial_fit(x(:6,:),binary(:6),[0,1])
        call reference%partial_fit(x(7:,:),binary(7:))
        expected=reference%decision_function(x)
        call require(maxval(abs(response(:,j)-expected(:,1)))<1.e-12_dp,'PA OVR incremental margins')
        select type(head=>ovr%estimators_(j)%estimator_)
        type is(passive_aggressive_classifier)
          call require(head%t_==reference%t_,'PA clone resets prototype sample clock')
          call require(head%average==base%average.and.head%loss==base%loss,'PA clone retains controls')
        class default
          error stop 'wrong PA streaming head type'
        end select
      end do
      call require(all(base%coef_==before),'PA wrapper preserves fitted prototype')
      response=ovo%decision_function(x)
      call require(all(shape(response)==[18,3]),'PA OVO streaming response shape')
    end do
  end do
  print *,'incremental PA multiclass reductions: PASS'
end program
