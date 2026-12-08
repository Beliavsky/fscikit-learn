program test_tree_storage
 use sklearn_common,only:dp,require
 use sklearn_tree,only:decision_tree_regressor,extra_tree_regressor,decision_tree_classifier,extra_tree_classifier,tree_pruning_path
 use sklearn_ensemble,only:random_forest_regressor,extra_trees_regressor,random_forest_classifier,extra_trees_classifier
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
 implicit none
 class(decision_tree_regressor),allocatable::r,owned
 class(decision_tree_classifier),allocatable::c
 type(random_forest_regressor)::forest
 type(extra_trees_regressor)::extra_forest
 type(random_forest_classifier)::class_forest
 type(extra_trees_classifier)::extra_class_forest
 type(decision_tree_regressor)::growing,gradient
 type(tree_pruning_path)::path
 type(legacy_random_state)::rng
 type(csr_matrix)::s
 type(csc_matrix)::cs
 real(dp)::x(96,3),yr(96,3),w(96)
 integer::yc(96,3),i,j,kind,storage,control,outputs
 real(dp),allocatable::saved(:,:),long_x(:,:),long_y(:)
 character(32)::mode
 call get_command_argument(1,mode)
 if(trim(mode)=='memory')then
  call memory();stop
 end if
 do i=1,96
  x(i,:)=[sin(real(i,dp)),real(mod(i,11),dp),cos(.3_dp*i)]
  yr(i,:)=[real(i,dp),sin(.4_dp*i),real(mod(i*i,13),dp)]
  yc(i,:)=[mod(i,3),mod(i/2,2),mod(i/3,4)]
 end do
 w=1;w(1:3)=0;s=csr_from_dense(x);cs=csc_from_csr(s)
 do storage=0,2
  do control=0,2
   do outputs=1,3,2
    do kind=1,2
     if(kind==1)then
      allocate(r,source=decision_tree_regressor());allocate(c,source=decision_tree_classifier())
     else
      allocate(r,source=extra_tree_regressor());allocate(c,source=extra_tree_classifier())
     end if
     r%random_state=17;c%random_state=17;r%max_depth=8;c%max_depth=8
     if(control==1)then
      r%max_leaf_nodes=7;c%max_leaf_nodes=7
     else if(control==2)then
      r%ccp_alpha=.1_dp;c%ccp_alpha=.05_dp
     end if
     select case(storage)
     case(0)
      if(outputs==1)then
       call r%fit(x,yr(:,1),w);call c%fit(x,yc(:,1),w)
      else
       call r%fit(x,yr,w);call c%fit(x,yc,w)
      end if
     case(1)
      if(outputs==1)then
       call r%fit(s,yr(:,1),w);call c%fit(s,yc(:,1),w)
      else
       call r%fit(s,yr,w);call c%fit(s,yc,w)
      end if
     case(2)
      if(outputs==1)then
       call r%fit(cs,yr(:,1),w);call c%fit(cs,yc(:,1),w)
      else
       call r%fit(cs,yr,w);call c%fit(cs,yc,w)
      end if
     end select
     call require(size(r%nodes_)==r%node_count_,'regression fitted node capacity')
     call require(size(c%nodes_)==c%node_count_,'classification fitted node capacity')
     call require(all(shape(r%predict_multi(s))==[96,outputs]),'trimmed regression outputs')
     call require(all(shape(c%predict_multi(s))==[96,outputs]),'trimmed classification outputs')
     allocate(owned,source=r);saved=owned%predict_multi(s)
     if(outputs==1)then
      call r%fit(s,2*yr(:,1)+1,w)
     else
      call r%fit(s,2*yr+1,w)
     end if
     call require(all(owned%predict_multi(s)==saved),'node array ownership after refit')
     call require(size(r%nodes_)==r%node_count_,'refit trims new nodes')
     path=c%cost_complexity_pruning_path(s,yc(:,:outputs),w)
     call require(size(c%nodes_)==c%node_count_,'pruning clone preserves compact caller')
     deallocate(r,c,owned)
    end do
   end do
  end do
 end do
 ! Exercise repeated doubling up to a fully grown binary tree.
 allocate(long_x(4096,1),long_y(4096));long_x(:,1)=[(real(i,dp),i=1,4096)];long_y=long_x(:,1)
 call growing%fit(long_x,long_y)
 call require(growing%node_count_==8191.and.size(growing%nodes_)==8191,'full tree growth and final capacity')
 call require(all(growing%predict(long_x)==long_y),'node values survived repeated growth')
 ! Internal streaming gradients can deliberately contain Source-accepted NaNs.
 call rng%seed(7);long_y=ieee_value(0._dp,ieee_quiet_nan)
 call gradient%fit_with_rng(long_x,long_y,rng)
 call require(size(gradient%nodes_)==1.and.gradient%node_count_==1,'early gradient return compacts storage')
 call require(ieee_is_nan(gradient%nodes_(1)%value),'early gradient state retained')
 forest%n_estimators=2;forest%max_depth=1;forest%warm_start=.true.;call forest%fit(s,yr)
 forest%n_estimators=7;call forest%fit(x,yr)
 do i=1,7;call require(size(forest%estimators_(i)%nodes_)==forest%estimators_(i)%node_count_,'warm forest compact tree');end do
 extra_forest%n_estimators=3;extra_forest%max_leaf_nodes=4;call extra_forest%fit(cs,yr)
 class_forest%n_estimators=3;class_forest%max_depth=2;call class_forest%fit(s,yc)
 extra_class_forest%n_estimators=3;extra_class_forest%ccp_alpha=.1_dp;call extra_class_forest%fit(cs,yc)
 do i=1,3
  call require(size(extra_forest%estimators_(i)%nodes_)==extra_forest%estimators_(i)%node_count_,'ExtraTrees compact storage')
  call require(size(class_forest%estimators_(i)%nodes_)==class_forest%estimators_(i)%node_count_,'classifier forest compact storage')
  call require(size(extra_class_forest%estimators_(i)%nodes_)==extra_class_forest%estimators_(i)%node_count_,'extra classifier compact storage')
 end do
 print *,'tree node storage passed'
contains
 subroutine memory()
  type(random_forest_regressor)::r
  type(csr_matrix)::features
  real(dp),allocatable::y(:),prediction(:)
  integer,allocatable::ptr(:)
  integer::n,i,total,header
  n=100000;allocate(ptr(n+1),y(n));ptr=1;y=2
  features=csr_from_arrays(n,1,ptr,[integer::],[real(dp)::])
  r%n_estimators=64;r%max_depth=1;call r%set_bootstrap(.false.);call r%fit(features,y)
  total=0
  do i=1,64
   call require(size(r%estimators_(i)%nodes_)==1,'constant forest retained unused node capacity')
   total=total+size(r%estimators_(i)%nodes_)
  end do
  prediction=r%predict(features);call require(all(prediction==2),'compact constant forest predictions')
  header=storage_size(r%estimators_(1)%nodes_(1))/8
  print *,'compact forest memory passed',total,header,2_int64*n*64*header
 end subroutine
end program
