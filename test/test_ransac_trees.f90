program test_ransac_trees
 use sklearn,only:dp,ransac_regressor,decision_tree_regressor,extra_tree_regressor,csr_matrix,csr_from_dense,csr_from_arrays,csc_from_csr
 use sklearn_csc,only:csc_matrix
 use sklearn_common,only:require
 use sklearn_tree,only:clone_tree_regression
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(decision_tree_regressor)::tree
 type(extra_tree_regressor)::extra
 type(ransac_regressor)::model
 type(csr_matrix)::sx
 type(csc_matrix)::cx
 type(legacy_random_state)::rng,reference
 class(*),allocatable::clone
 real(dp)::x(25,3),y(25,2),w(25)
 real(dp),allocatable::before(:,:),after(:,:),prediction(:,:)
 integer::i,j,kind,mode,discard,expected,actual
 do j=1,3
 do i=1,25
 x(i,j)=sin(.31_dp*i*j)
 end do
 end do
 y(:,1)=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp;y(:,2)=.2_dp*x(:,1)+.5_dp*x(:,2)+1
 w=[(1._dp+.1_dp*mod(i,5),i=1,25)];sx=csr_from_dense(x);cx=csc_from_csr(sx)
 tree%max_depth=3;tree%random_state=73
 call tree%set_max_features(.67_dp);call tree%set_min_samples_leaf(.12_dp);call tree%set_min_samples_split(.3_dp)
 call tree%fit(x,2*y,w);before=tree%predict_multi(x)
 call clone_tree_regression(tree,clone)
 select type(copy=>clone)
 type is(decision_tree_regressor)
 call require(.not.allocated(copy%nodes_).and.copy%n_features_in_==0,'tree clone removes learned state')
 call copy%fit(x,2*y,w);after=copy%predict_multi(x)
 call require(all(before==after),'tree clone preserves private fractional constructor controls')
 class default;call require(.false.,'tree clone preserves dynamic type')
 end select
 deallocate(clone)
 do mode=0,5
 call rng%seed(42);call reference%seed(42);discard=reference%integer_index(2147483647)
 select case(mode)
 case(0);call tree%fit_with_rng(x,y(:,1),rng,w)
 case(1);call tree%fit_with_rng(x,y,rng,w)
 case(2);call tree%fit_with_rng(sx,y(:,1),rng,w)
 case(3);call tree%fit_with_rng(sx,y,rng,w)
 case(4);call tree%fit_with_rng(cx,y(:,1),rng,w)
 case(5);call tree%fit_with_rng(cx,y,rng,w)
 end select
 actual=rng%integer_index(1000000);expected=reference%integer_index(1000000)
 call require(actual==expected,'tree fit consumes one seed from shared RandomState')
 end do
 do kind=0,1
 if(allocated(model%base_estimator))deallocate(model%base_estimator)
 if(kind==0)then
 call tree%fit(x,2*y,w);before=tree%predict_multi(x);tree%random_state=-1
 allocate(model%base_estimator,source=tree)
 else
 extra%max_depth=3;call extra%fit(x,2*y,w);before=extra%predict_multi(x);extra%random_state=-1
 allocate(model%base_estimator,source=extra)
 end if
 model%min_samples=8;model%max_trials=2;model%residual_threshold=10
 call model%fit(sx,y,w);prediction=model%predict_matrix(cx)
 call require(all(model%inlier_mask_).and.all(shape(prediction)==[25,2]),'direct weighted tree RANSAC shapes')
 select type(prototype=>model%base_estimator)
 class is(decision_tree_regressor)
 after=prototype%predict_multi(x);call require(all(before==after),'RANSAC leaves prefitted tree prototype unchanged')
 call require(prototype%random_state==-1,'RANSAC overrides clone seed without changing prototype')
 end select
 if(kind==1)then
 select type(fitted=>model%base_estimator_)
 type is(extra_tree_regressor);call require(fitted%random_thresholds,'RANSAC retains ExtraTree splitter')
 class default;call require(.false.,'RANSAC preserves ExtraTree type')
 end select
 end if
 end do
 sx=csr_from_arrays(25,1048576,[(i,i=1,26)],[(10000*i,i=1,25)],spread(1._dp,1,25))
 deallocate(model%base_estimator);tree%random_state=73;allocate(model%base_estimator,source=tree)
 call model%fit(sx,y,w);prediction=model%predict_matrix(sx)
 call require(model%n_features_in_==1048576.and.all(shape(prediction)==[25,2]),'wide sparse tree RANSAC avoids dense features')
 print *,'Direct tree RANSAC and shared tree RNG variants PASS'
end program
