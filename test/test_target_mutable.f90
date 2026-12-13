program test_target_mutable
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_frozen,only:frozen_estimator
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(iterative_imputer)::imputer
 type(pipeline)::base,outer
 type(transformed_target_regressor),target::model
 type(transformed_target_regressor)::manual
 type(frozen_estimator)::frozen
 type(standard_scaler)::transformer
 type(ridge)::reg
 real(dp)::x(24,4),y(24),w(9),score,reference
 real(dp),allocatable::a(:),b(:)
 integer::i,j
 character(32)::mode
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=2+x(i,1)-.7_dp*x(i,2)+x(i,3)
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 w=[(1._dp+.1_dp*i,i=1,9)]
 imputer%missing_is_nan=.false.;imputer%missing_values=-99
 imputer%sample_posterior=.true.;imputer%random_state=42;imputer%max_iter=2;imputer%tol=0
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 allocate(base%steps(2));base%steps(1)%name='impute';base%steps(2)%name='reg'
 allocate(base%steps(1)%model,source=imputer);allocate(base%steps(2)%model,source=reg)
 allocate(model%regressor,source=base);allocate(model%transformer,source=transformer)
 call get_command_argument(1,mode)
 if(trim(mode)=='unfitted')then
  a=model%predict_mutable(x(:9,:));error stop 'unfitted mutable target prediction was accepted'
 end if
 call model%fit(x,y);manual=model
 if(trim(mode)=='readonly')then
  a=model%predict(x(:9,:));error stop 'readonly posterior target prediction was accepted'
 else if(trim(mode)=='sparse')then
  a=model%predict_mutable(csr_from_dense(x(:9,:)));error stop 'sparse iterative input was accepted'
 end if
 a=model%predict_mutable(x(:9,:));b=manual%predict_mutable(x(:9,:))
 call require(all(a==b),'mutable target prediction preserves independently copied posterior state')
 frozen%estimator=>model
 score=frozen%score_mutable(x(:9,:),y(:9),w);reference=manual%score_mutable(x(:9,:),y(:9),w)
 call require(abs(score-reference)<1.e-14_dp,'frozen transformed-target score reaches the actual learned regressor')
 a=model%predict_mutable(x(:9,:));b=manual%predict_mutable(x(:9,:))
 call require(all(a==b),'frozen target score advances shared state once')
 allocate(outer%steps(1));outer%steps(1)%name='target';allocate(outer%steps(1)%model,source=model)
 call outer%fit(x,y)
 select type(fitted=>outer%steps(1)%model)
 type is(transformed_target_regressor);manual=fitted
 end select
 a=outer%predict_mutable(x(:9,:));b=manual%predict_mutable(x(:9,:))
 call require(all(a==b),'Pipeline terminal mutable prediction enters the target wrapper')
 score=outer%score_mutable(x(:9,:),y(:9),w);reference=manual%score_mutable(x(:9,:),y(:9),w)
 call require(abs(score-reference)<1.e-14_dp,'Pipeline terminal mutable score enters the target wrapper')
 print *,'mutable target prediction, frozen ownership and Pipeline scoring passed'
end program
