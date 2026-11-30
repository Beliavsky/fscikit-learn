program test_neighbor_dummy_matrix
 use sklearn,only:dp,kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier,dummy_classifier,dummy_regressor, &
  cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction, &
  validation_curve,validation_curve_result,param,grid_search_cv,get_scorer,named_scorer
 use sklearn_common,only:require
 use sklearn_metrics,only:accuracy_score,mean_squared_error
 implicit none
 type(kneighbors_classifier)::knc,manual_class
 type(kneighbors_regressor)::knr,paired_reg
 type(radius_neighbors_classifier)::radius
 type(dummy_classifier)::baseline
 type(dummy_regressor)::regression
 type(cross_validation_options)::options,reg_options,prob_options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::prediction,paired,prob
 type(validation_curve_result)::curve
 type(grid_search_cv)::search
 type(named_scorer)::scorer
 real(dp)::x(36,3),y(36,2),distance(36,36),weights(36),expected
 integer::i,j,labels(36,2)
 integer,allocatable::ids(:),test(:),classes(:,:)
 do i=1,36
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
  labels(i,:)=[mod(i,2),mod(i/2,2)]
 end do
 y(:,1)=2*x(:,1)+x(:,2);y(:,2)=x(:,1)-x(:,3);weights=[(real(i,dp),i=1,36)]
 do i=1,36
  do j=1,36
   distance(i,j)=sqrt(sum((x(i,:)-x(j,:))**2))
  end do
 end do
 options%cv=3;options%scoring='accuracy';options%return_indices=.true.;knc%n_neighbors=3
 cv=cross_validate(knc,x,labels,options)
 call require(.not.allocated(knc%y_matrix_),'matrix neighbor CV preserves prototype')
 prediction=cross_val_predict(knc,x,labels,options)
 do i=1,3
  ids=cv%indices(i)%train;test=cv%indices(i)%test
  manual_class=knc;call manual_class%fit(x(ids,:),labels(ids,:))
  classes=manual_class%predict_matrix(x(test,:))
  call require(all(classes==int(prediction%values(test,:))),'neighbor OOF rows match independent fits')
  call require(cv%test_score(i,1)==accuracy_score(labels(test,:),classes),'neighbor matrix scorer adapter')
 end do
 reg_options%cv=3;reg_options%scoring='neg_mean_squared_error';knr%n_neighbors=3;paired_reg=knr
 paired_reg%metric='precomputed'
 prediction=cross_val_predict(knr,x,y,reg_options)
 paired=cross_val_predict(paired_reg,distance,y,reg_options)
 call require(maxval(abs(prediction%values-paired%values))<1.e-12_dp,'precomputed neighbor CV slices both distance axes')
 prob_options=options;prob_options%method='predict_proba'
 prob=cross_val_predict(knc,x,labels,prob_options)
 call require(size(prob%outputs)==2.and.all(prob%outputs(1)%classes==[0,1]),'neighbor probability response metadata')
 call require(all(abs(sum(prob%outputs(1)%values,dim=2)-1)<1.e-14_dp),'neighbor OOF probability normalization')
 call baseline%fit(x,labels,weights);scorer=get_scorer('roc_auc')
 expected=scorer%score(baseline,x,labels)
 call require(expected==.5_dp,'dummy matrix probability scorer response compression')
 call require(all(baseline%distributions_(1)%classes==[0,1]),'dummy fitted class distributions')
 regression%strategy='constant';regression%constant_values=[.5_dp,-.5_dp]
 cv=cross_validate(regression,x,y,reg_options,weights)
 do i=1,3
  test=[(j,j=(i-1)*12+1,i*12)]
  expected=-mean_squared_error(y(test,:),spread(regression%constant_values,1,12))
  call require(abs(expected-cv%test_score(i,1))<1.e-14_dp,'dummy output-array constants survive cloning')
 end do
 radius%radius=.0001_dp;radius%outlier_mode='most_frequent'
 prediction=cross_val_predict(radius,x,labels,options)
 call require(all(shape(prediction%values)==shape(labels)),'radius outlier label matrix adapter')
 curve=validation_curve(knr,x,y,'n_neighbors',[param(1),param(3)],reg_options)
 call require(all(shape(curve%test_score)==[2,3]),'neighbor matrix validation-curve parameter adapter')
 allocate(search%estimator,source=regression);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='strategy';search%param_grid(1)%axes(1)%values=[param('mean'),param('median')]
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y,weights)
 prediction%values=search%predict_matrix(x)
 call require(all(shape(prediction%values)==shape(y)),'dummy matrix search fit/refit adapter')
 print *,'neighbor and dummy matrix integration tests passed'
end program
