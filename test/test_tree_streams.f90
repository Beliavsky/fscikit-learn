program test_tree_streams
 use sklearn,only:dp,decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,tree_pruning_path
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 class(decision_tree_classifier),allocatable::classifier
 class(decision_tree_regressor),allocatable::regressor
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(tree_pruning_path)::path
 type(legacy_random_state)::r,s
 real(dp)::x(23,4),discard,left,right
 real(dp),allocatable::y(:,:),fit_weight(:)
 integer,allocatable::yc(:,:)
 integer::role,kind,form,storage,q,i,repeat,seed
 do i=1,23
  x(i,:)=[real(i,dp),sin(real(i,dp)),cos(real(i,dp)),real(mod(i,4),dp)]
 end do
 a=csr_from_dense(x);c=csc_from_csr(a);allocate(fit_weight(23));fit_weight=1;fit_weight(1)=0
 do kind=0,1
  if(kind==0)then
   allocate(decision_tree_classifier::classifier);allocate(decision_tree_regressor::regressor)
  else
   allocate(extra_tree_classifier::classifier);allocate(extra_tree_regressor::regressor)
  end if
  classifier%max_depth=4;regressor%max_depth=4;classifier%random_state=-1;regressor%random_state=-1
  classifier%max_leaf_nodes=6;regressor%max_leaf_nodes=6;classifier%ccp_alpha=1.e-8_dp;regressor%ccp_alpha=1.e-8_dp
  do role=0,1
   do form=0,2
    q=1;if(form==2)q=2
    allocate(y(23,q),yc(23,q))
    do i=1,23
     y(i,:)=real(i,dp);yc(i,1)=mod(i,3)
     if(q==2)then
      y(i,2)=sin(real(i,dp));yc(i,2)=mod(i,2)
     end if
    end do
    do storage=0,2
     call r%seed(42);discard=r%normal();s=r
     do repeat=1,2
      call train(r);seed=s%integer_index(2147483647)
      if(role==0)then
       do i=1,classifier%node_count_
        if(classifier%nodes_(i)%left==0)call require(.not.classifier%nodes_(i)%missing_go_left,'pruned classifier leaf missing-direction metadata')
       end do
      else
       do i=1,regressor%node_count_
        if(regressor%nodes_(i)%left==0)call require(.not.regressor%nodes_(i)%missing_go_left,'pruned regressor leaf missing-direction metadata')
       end do
      end if
      call pruning(r);call require(size(path%ccp_alphas)>0,'tree stream pruning path exists')
      call require(r%raw_uint32()==s%raw_uint32(),'public tree fitting draws one seed and pruning clones the stream')
      left=r%uniform();right=s%uniform();call require(left==right,'tree uniform continuation')
      left=r%normal();right=s%normal();call require(left==right,'tree Gaussian cache continuation')
     end do
    end do
    deallocate(y,yc)
   end do
  end do
  deallocate(classifier,regressor)
 end do
 print *,'Tree dense/CSR/CSC vector/matrix borrowed fits and cloned pruning streams: PASS'
contains
 subroutine train(state)
  type(legacy_random_state),optional,intent(inout)::state
  select case(storage)
  case(0)
   if(role==0)then
    if(form==0)then
     call classifier%fit(x,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     call classifier%fit(x,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     call regressor%fit(x,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     call regressor%fit(x,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(1)
   if(role==0)then
    if(form==0)then
     call classifier%fit(a,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     call classifier%fit(a,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     call regressor%fit(a,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     call regressor%fit(a,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(2)
   if(role==0)then
    if(form==0)then
     call classifier%fit(c,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     call classifier%fit(c,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     call regressor%fit(c,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     call regressor%fit(c,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  end select
 end subroutine
 subroutine pruning(state)
  type(legacy_random_state),optional,intent(in)::state
  select case(storage)
  case(0)
   if(role==0)then
    if(form==0)then
     path=classifier%cost_complexity_pruning_path(x,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=classifier%cost_complexity_pruning_path(x,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     path=regressor%cost_complexity_pruning_path(x,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=regressor%cost_complexity_pruning_path(x,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(1)
   if(role==0)then
    if(form==0)then
     path=classifier%cost_complexity_pruning_path(a,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=classifier%cost_complexity_pruning_path(a,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     path=regressor%cost_complexity_pruning_path(a,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=regressor%cost_complexity_pruning_path(a,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(2)
   if(role==0)then
    if(form==0)then
     path=classifier%cost_complexity_pruning_path(c,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=classifier%cost_complexity_pruning_path(c,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     path=regressor%cost_complexity_pruning_path(c,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=regressor%cost_complexity_pruning_path(c,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  end select
 end subroutine
end program
