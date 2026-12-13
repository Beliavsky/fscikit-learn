program test_recursive_missing
 use sklearn_common,only:dp,require
 use sklearn_recursive_selection,only:rfe,rfecv
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_linear_model,only:ridge
 use sklearn_metrics,only:mean_squared_error
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan,ieee_positive_inf,ieee_is_finite
 implicit none
 type(rfe)::selector
 type(rfecv)::cv
 type(decision_tree_regressor)::tree
 type(ridge)::reg
 type(csr_matrix)::stored,selected,restored
 type(csc_matrix)::columns
 real(dp)::x(36,5),q(36,5),y(36),value,expected
 real(dp),allocatable::mapped(:,:),prediction(:)
 integer::i,j
 character(32)::mode
 do i=1,36
  do j=1,5
   x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp)
  enddo
 enddo
 y=3*x(:,2)-2*x(:,4)
 q=x;tree%max_depth=4;tree%random_state=7
 call get_command_argument(1,mode)
 if(trim(mode)=='fit_inf')then
  x(1,1)=ieee_value(0._dp,ieee_positive_inf);call selector%fit(x,y,tree);error stop 'infinity accepted'
 endif
 if(trim(mode)=='strict_transform'.or.trim(mode)=='dynamic_tag')then
  if(trim(mode)=='strict_transform')tree%criterion='absolute_error'
  allocate(selector%estimator,source=tree);call selector%fit(x,y)
  if(trim(mode)=='dynamic_tag')then
   select type(base=>selector%estimator)
   type is(decision_tree_regressor);base%criterion='absolute_error'
   end select
  endif
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
  mapped=selector%transform(x);error stop 'strict transform accepted missing values'
 endif
 if(trim(mode)=='score')then
  reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
  cv%cv=3;cv%scoring='neg_mean_squared_error';call cv%fit(x,y,reg)
  prediction=cv%predict(x);expected=-mean_squared_error(y,prediction);value=cv%score(x,y)
  call require(abs(value-expected)<1.e-13_dp,'RFECV public score retains its configured scorer')
 else
  do j=1,5
   do i=j+3,36,j+3
    x(i,j)=ieee_value(0._dp,ieee_quiet_nan)
   enddo
  enddo
  select case(trim(mode))
  case('ridge_nan');call selector%fit(x,y,reg);error stop 'ridge accepted missing values'
  case('absolute_nan');tree%criterion='absolute_error';call selector%fit(x,y,tree);error stop 'absolute error accepted missing values'
  case('sparse_nan');stored=csr_from_dense(x);call selector%fit(stored,y,tree);error stop 'sparse tree accepted missing values'
  end select
  selector%n_features_to_select=2;call selector%fit(x,y,tree)
  mapped=selector%transform(x)
  call require(any(ieee_is_nan(mapped)),'RFE transform must preserve allowed missing values')
  if(trim(mode)=='inverse_nan')then
   mapped=selector%inverse_transform(mapped);error stop 'dense inverse accepted missing values'
  endif
  stored=csr_from_dense(x);selected=selector%transform(stored);columns=csc_from_csr(stored)
  restored=selector%transform(columns)
  call require(count(ieee_is_nan(selected%data))==count(ieee_is_nan(mapped)),'CSR transform preserves missing values')
  call require(count(ieee_is_nan(restored%data))==count(ieee_is_nan(mapped)),'CSC transform preserves missing values')
  columns=selector%inverse_transform(selected)
  call require(count(ieee_is_nan(columns%data))==count(ieee_is_nan(mapped)),'sparse inverse preserves missing values')
  q(1,1)=ieee_value(0._dp,ieee_positive_inf);mapped=selector%transform(q)
  stored=csr_from_dense(q);selected=selector%transform(stored)
  call require(count(.not.ieee_is_finite(mapped))==count(.not.ieee_is_finite(selected%data)),'tag-based transform permits infinity')
  prediction=selector%predict(x);value=selector%score(x,y)
  call require(size(prediction)==36.and.value<=1,'RFE delegates missing-data predictions and scores')
 endif
 print *,'recursive selector missing-data and configured scoring passed'
end program
