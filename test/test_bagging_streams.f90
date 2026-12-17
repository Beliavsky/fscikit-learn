program test_bagging_streams
 use sklearn,only:dp,bagging_classifier,bagging_regressor,decision_tree_classifier,decision_tree_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(bagging_classifier)::bc
 type(bagging_regressor)::br
 type(decision_tree_classifier)::tc
 type(decision_tree_regressor)::tr
 type(kneighbors_classifier)::knn
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state)::r,s
 real(dp),allocatable::y(:,:)
 real(dp)::x(31,3),fit_weight(31),discard,left,right
 integer::yc(31),role,storage,phase,i,draw
 do i=1,31
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)];yc(i)=mod(i,3)
 end do
 fit_weight=1;a=csr_from_dense(x);c=csc_from_csr(a);tc%max_depth=3;tr%max_depth=3
 allocate(bc%estimator,source=tc);allocate(br%estimator,source=tr)
 do role=0,3
  allocate(y(31,merge(2,1,role==3)))
  do i=1,31
   y(i,:)=real(i,dp)
  end do
  do storage=0,2
   call r%seed(42);discard=r%normal();s=r
   do phase=1,3
    bc%random_state=-1;br%random_state=-1
    bc%n_estimators=3;br%n_estimators=3;bc%warm_start=phase>1;br%warm_start=phase>1
    if(phase==3)then
     bc%n_estimators=5;br%n_estimators=5
    end if
    call train(r)
    if(phase/=2)then
     do i=1,merge(3,5,phase==1)
      draw=s%integer_index(2147483647)
     end do
    end if
    left=r%normal();right=s%normal();call require(left==right,'bagging cold/no-growth/growing seed and Gaussian-cache counts')
   end do
  end do
  deallocate(y)
 end do
 deallocate(bc%estimator);allocate(bc%estimator,source=knn)
 bc%warm_start=.false.;bc%n_estimators=3;call r%seed(17)
 call bc%fit(x,yc,random_state=r);s=r;bc%warm_start=.true.
 call bc%fit(x,yc,sample_weight=fit_weight,random_state=r)
 left=r%normal();right=s%normal();call require(left==right,'no-growth bagging skips unused base weight-support validation')
 print *,'Bagging borrowed streams for all dense/CSR/CSC target forms: PASS'
contains
 subroutine train(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(role==0)then
    call bc%fit(x,yc,sample_weight=fit_weight,random_state=state)
   else if(role==1)then
    call br%fit(x,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call br%fit(x,y,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(role==0)then
    call bc%fit(a,yc,sample_weight=fit_weight,random_state=state)
   else if(role==1)then
    call br%fit(a,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call br%fit(a,y,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(role==0)then
    call bc%fit(c,yc,sample_weight=fit_weight,random_state=state)
   else if(role==1)then
    call br%fit(c,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call br%fit(c,y,sample_weight=fit_weight,random_state=state)
   end if
  end select
 end subroutine
end program
